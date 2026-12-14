"""Fused fp32 Metal kernels for oblate planets (hybrid laws).

The mathematics is ``oblate.py``'s (read its docstring first); this module
transcribes it per point, in registers, and adds the orbit and the exposure
rule as ``metal_hybrid`` does for spherical planets. Nothing here edits an
existing kernel: the oblate device functions and tau bodies are their own
source, and the shared fragments (the hybrid law constants, the spherical
hybrid columns used below f_sw, the exposure edges, the eccentric Kepler
solve) are included, not changed.

Per point the work splits in two, exactly as the reference graph's
stop-gradients split it:

* **the detached solve** (plain float, ``ob_solve``): the regime, the limb
  crossings and arcs, each level's four quartic roots, and the near-double
  pair selection. The roots are seeded by Ferrari's closed form, then
  polished (Aberth, Newton) and checked, wherever the quartic is well
  conditioned for it (|S2| >= 3e-3 |S1|: all but nearly circular planets).
  Otherwise, and for any quartic that fails the check, the seeds come from
  the same balanced, Wilkinson-shifted complex QR on the companion matrix
  as ``oblate._qr_seeds`` (Metal has no eigensolver), the point's other
  levels warm-started from the first;
* **the live evaluation** (``ob_eval<T>``): coefficients, Fourier sums,
  one live Newton step per root, residues, continued logarithms, the pair
  formula with its Bairstow step, and the corner term.

``ob_eval`` is a template. Instantiated on ``float`` it is the forward
kernel; on ``dv`` -- a value with four tangents, d/d(x0, y0, A, B) -- it is
the VJP's per-point Jacobian, the derivative of exactly the function the
forward computes, with the same frozen pieces as the graph's autodiff. The
orbit, the principal frame and the axes then chain by hand.

Below f_sw = 1e-5 a chain takes the spherical hybrid columns (the reference
graph's switch in fp32): the flattening's own effect, ~4e-3 f of a column,
is under 4e-8 below the switch -- fp32 noise. Its slope is not, so the VJP
takes d/df there from the ellipse at f = f_sw (an O(f_sw) bias, as the
graph): a fit can start at f = 0.

A tidally locked planet (``oblate_tau.tidal_outline``) is a set of orbit
plug-ins, "tri", "triecc" and "trieccew": each node sets its own (r, f,
theta) before the same ``ob_cols``, and the VJP chains the point's gradient
in them into r2, q, the twist, and the angle along the orbit and cos i
(``ob_tri_chain``). The other plug-ins' sources do not change.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from . import metal as M
from .hybrid import get_law
from .metal_hybrid import _f, _hyb_header, _law_tag

__all__ = ["flux_dev_from_tau_oblate_kernel"]

_F_SW32 = 1e-5


# ---------------------------------------------------------------------------
# device code
# ---------------------------------------------------------------------------

_OB_FN = r"""
// ============================ dual numbers =============================
// a value and its derivatives d/d(x0, y0, A, B)
struct dv {
    float v; float4 d;
    dv() {}
    dv(float a) : v(a), d(float4(0.0f)) {}
    dv(float a, float4 b) : v(a), d(b) {}
};
inline dv operator+(dv a, dv b) { return dv(a.v + b.v, a.d + b.d); }
inline dv operator+(dv a, float b) { return dv(a.v + b, a.d); }
inline dv operator+(float a, dv b) { return dv(a + b.v, b.d); }
inline dv operator-(dv a, dv b) { return dv(a.v - b.v, a.d - b.d); }
inline dv operator-(dv a, float b) { return dv(a.v - b, a.d); }
inline dv operator-(float a, dv b) { return dv(a - b.v, -b.d); }
inline dv operator-(dv a) { return dv(-a.v, -a.d); }
inline dv operator*(dv a, dv b) { return dv(a.v * b.v, a.v * b.d + b.v * a.d); }
inline dv operator*(dv a, float b) { return dv(a.v * b, a.d * b); }
inline dv operator*(float a, dv b) { return dv(a * b.v, a * b.d); }
inline dv operator/(dv a, dv b) {
    float q = a.v / b.v;
    return dv(q, (a.d - q * b.d) / b.v);
}
inline dv operator/(dv a, float b) { return dv(a.v / b, a.d / b); }
inline dv operator/(float a, dv b) {
    float q = a / b.v;
    return dv(q, (-q / b.v) * b.d);
}
inline float t_val(float a) { return a; }
inline float t_val(dv a) { return a.v; }
inline float t_log(float a) { return metal::precise::log(a); }
inline dv t_log(dv a) { return dv(metal::precise::log(a.v), a.d / a.v); }
inline float t_atan2(float y, float x) { return metal::precise::atan2(y, x); }
inline dv t_atan2(dv y, dv x) {
    float r2 = x.v * x.v + y.v * y.v;
    return dv(metal::precise::atan2(y.v, x.v), (x.v * y.d - y.v * x.d) / r2);
}
// strip the tangent (a stop-gradient): v - t_nograd(v) is a pure tangent
inline float t_nograd(float a) { return a; }
inline dv t_nograd(dv a) { return dv(a.v); }

// ====================== complex numbers over T ==========================
template <typename T> struct cx {
    T re; T im;
    cx() {}
    cx(T a, T b) : re(a), im(b) {}
};
template <typename T> inline cx<T> operator+(cx<T> a, cx<T> b) {
    return cx<T>(a.re + b.re, a.im + b.im);
}
template <typename T> inline cx<T> operator-(cx<T> a, cx<T> b) {
    return cx<T>(a.re - b.re, a.im - b.im);
}
template <typename T> inline cx<T> operator-(cx<T> a) {
    return cx<T>(-a.re, -a.im);
}
template <typename T> inline cx<T> operator*(cx<T> a, cx<T> b) {
    return cx<T>(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
template <typename T> inline cx<T> operator/(cx<T> a, cx<T> b) {
    T d = b.re * b.re + b.im * b.im;
    return cx<T>((a.re * b.re + a.im * b.im) / d,
                 (a.im * b.re - a.re * b.im) / d);
}
template <typename T> inline cx<T> c_sc(cx<T> a, T s) {
    return cx<T>(a.re * s, a.im * s);
}
template <typename T> inline cx<T> c_scf(cx<T> a, float s) {
    return cx<T>(a.re * s, a.im * s);
}
template <typename T> inline cx<T> c_conj(cx<T> a) { return cx<T>(a.re, -a.im); }
template <typename T> inline cx<T> c_const(float2 a) {
    return cx<T>(T(a.x), T(a.y));
}
template <typename T> inline cx<T> c_real(T a) { return cx<T>(a, T(0.0f)); }
template <typename T> inline cx<T> c_i(cx<T> a) { return cx<T>(-a.im, a.re); }
template <typename T> inline T c_arg(cx<T> a) { return t_atan2(a.im, a.re); }
template <typename T> inline T c_logabs(cx<T> a) {
    return 0.5f * t_log(a.re * a.re + a.im * a.im);
}
template <typename T> inline float2 c_val(cx<T> a) {
    return float2(t_val(a.re), t_val(a.im));
}

// ===================== complex float2 (the solve) ========================
inline float2 cm(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
inline float2 cdiv(float2 a, float2 b) {
    float d = b.x * b.x + b.y * b.y;
    return float2((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}
inline float2 cj(float2 a) { return float2(a.x, -a.y); }
inline float ca2(float2 a) { return a.x * a.x + a.y * a.y; }
inline float cab(float2 a) { return metal::precise::sqrt(ca2(a)); }
inline float carg(float2 a) { return metal::precise::atan2(a.y, a.x); }
inline float2 cexpi(float t) {
    return float2(metal::precise::cos(t), metal::precise::sin(t));
}
inline float ob_mod2pi(float t) {
    return t - MP_TWO_PI * metal::floor(t / MP_TWO_PI);
}
// principal square root, cancellation-free (oblate._csqrt)
inline float2 csq(float2 a) {
    float m = cab(a);
    float t = metal::precise::sqrt(max(0.5f * (m + fabs(a.x)), 0.0f));
    float q = (t > 0.0f) ? a.y / (2.0f * t) : 0.0f;
    return (a.x >= 0.0f) ? float2(t, q)
                         : float2(fabs(q), (a.y >= 0.0f) ? t : -t);
}
inline float2 ob_D(float2 z, float S0, float2 S1, float S2, float p) {
    float2 t = z * S2 + S1;
    t = cm(t, z) + float2(S0 - p, 0.0f);
    t = cm(t, z) + cj(S1);
    return cm(t, z) + float2(S2, 0.0f);
}
inline float2 ob_dD(float2 z, float S0, float2 S1, float S2, float p) {
    float2 t = z * (4.0f * S2) + S1 * 3.0f;
    t = cm(t, z) + float2(2.0f * (S0 - p), 0.0f);
    return cm(t, z) + cj(S1);
}

// ------------- the 4x4 eigensolver (oblate._qr_seeds, verbatim) ----------
inline void ob_givens(float2 x, float2 y, thread float *c, thread float2 *s) {
    float xa = cab(x);
    float rho = metal::precise::sqrt(xa * xa + ca2(y));
    float2 ph = (xa > 0.0f) ? x / xa : float2(1.0f, 0.0f);
    if (rho > 0.0f) {
        *c = xa / rho;
        *s = cm(ph, cj(y)) * (1.0f / rho);
    } else {
        *c = 1.0f;
        *s = float2(0.0f);
    }
}
inline float2 ob_wilkinson(float2 a, float2 b, float2 c, float2 d) {
    float2 h = (a - d) * 0.5f;
    float2 bc = cm(b, c);
    float2 disc = csq(cm(h, h) + bc);
    float2 den1 = h + disc, den2 = h - disc;
    float2 den = (ca2(den1) >= ca2(den2)) ? den1 : den2;
    return (ca2(den) > 0.0f) ? d - cdiv(bc, den) : d;
}
inline void ob_qr_sweep(thread float2 (&H)[4][4], int m) {
    float2 sig = ob_wilkinson(H[m - 2][m - 2], H[m - 2][m - 1],
                              H[m - 1][m - 2], H[m - 1][m - 1]);
    for (int i = 0; i < m; ++i) H[i][i] -= sig;
    float cs[3]; float2 sn[3];
    for (int k = 0; k < m - 1; ++k) {
        ob_givens(H[k][k], H[k + 1][k], &cs[k], &sn[k]);
        for (int j = k; j < m; ++j) {
            float2 x = H[k][j], y = H[k + 1][j];
            H[k][j] = x * cs[k] + cm(sn[k], y);
            H[k + 1][j] = y * cs[k] - cm(cj(sn[k]), x);
        }
    }
    for (int k = 0; k < m - 1; ++k) {
        int top = min(k + 2, m - 1);
        for (int i = 0; i <= top; ++i) {
            float2 x = H[i][k], y = H[i][k + 1];
            H[i][k] = x * cs[k] + cm(y, cj(sn[k]));
            H[i][k + 1] = y * cs[k] - cm(x, sn[k]);
        }
    }
    for (int i = 0; i < m; ++i) H[i][i] += sig;
}
inline void ob_qr_seeds(float S0, float2 S1, float S2, float p,
                        thread float2 *zs) {
    float inv = 1.0f / ((fabs(S2) > 0.0f) ? S2 : 1.0f);
    float2 H[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) H[i][j] = float2(0.0f);
    H[0][0] = -(S1 * inv);
    H[0][1] = float2(-(S0 - p) * inv, 0.0f);
    H[0][2] = -(cj(S1) * inv);
    H[0][3] = float2(-1.0f, 0.0f);
    H[1][0] = float2(1.0f, 0.0f);
    H[2][1] = float2(1.0f, 0.0f);
    H[3][2] = float2(1.0f, 0.0f);
    for (int pass = 0; pass < OB_BALANCE; ++pass) {
        for (int i = 0; i < 4; ++i) {
            float cn = 0.0f, rn = 0.0f;
            for (int j = 0; j < 4; ++j) {
                if (j == i) continue;
                cn += cab(H[j][i]);
                rn += cab(H[i][j]);
            }
            float f = (cn > 0.0f && rn > 0.0f)
                      ? metal::precise::sqrt(rn / cn) : 1.0f;
            float finv = 1.0f / f;
            for (int j = 0; j < 4; ++j) {
                if (j == i) continue;
                H[j][i] *= f;
                H[i][j] *= finv;
            }
        }
    }
    // early deflation: the trailing subdiagonal at rounding relative to
    // its neighbours (LAPACK's test); the sweep counts are the caps
    for (int s = 0; s < OB_SWEEP4; ++s) {
        ob_qr_sweep(H, 4);
        if (cab(H[3][2]) <= OB_DEFL * (cab(H[3][3]) + cab(H[2][2]))) break;
    }
    for (int s = 0; s < OB_SWEEP3; ++s) {
        ob_qr_sweep(H, 3);
        if (cab(H[2][1]) <= OB_DEFL * (cab(H[2][2]) + cab(H[1][1]))) break;
    }
    float2 h = (H[0][0] - H[1][1]) * 0.5f;
    float2 disc = csq(cm(h, h) + cm(H[0][1], H[1][0]));
    float2 mid = (H[0][0] + H[1][1]) * 0.5f;
    zs[0] = mid + disc;
    zs[1] = mid - disc;
    zs[2] = H[2][2];
    zs[3] = H[3][3];
}

// Aberth (at most OB_ABERTH iterations, stopping once every correction is
// at rounding) then ``newton`` Newton polishes (oblate._aberth: two). The
// live evaluation takes one Newton step from these frozen roots and
// differentiates it, which is the implicit derivative only at convergence:
// rough (Ferrari) seeds take OB_NEWTON polishes, for gradients as accurate
// as from QR or warm-started seeds.
inline void ob_aberth(float S0, float2 S1, float S2, float p, thread float2 *z,
                      int newton) {
    for (int it = 0; it < OB_ABERTH; ++it) {
        float2 rr[4];
        for (int i = 0; i < 4; ++i)
            rr[i] = cdiv(ob_D(z[i], S0, S1, S2, p), ob_dD(z[i], S0, S1, S2, p));
        float2 nz[4];
        bool done = true;
        for (int i = 0; i < 4; ++i) {
            float2 s = float2(0.0f);
            for (int j = 0; j < 4; ++j)
                if (j != i) s += cdiv(float2(1.0f, 0.0f), z[i] - z[j]);
            float2 corr = cdiv(rr[i], float2(1.0f, 0.0f) - cm(rr[i], s));
            nz[i] = z[i] - corr;
            done = done && (cab(corr) <= OB_ATOL * (1.0f + cab(z[i])));
        }
        for (int i = 0; i < 4; ++i) z[i] = nz[i];
        if (done) break;
    }
    for (int it = 0; it < newton; ++it)
        for (int i = 0; i < 4; ++i)
            z[i] = z[i] - cdiv(ob_D(z[i], S0, S1, S2, p),
                               ob_dD(z[i], S0, S1, S2, p));
}
// all four roots and only them: small residuals, and Vieta's sum
// (-S1/S2) and product (1) -- a duplicated root standing in for a missing
// one fails the sum or the product
inline bool ob_good(thread const float2 *z, float S0, float2 S1, float S2,
                    float p) {
    float2 sum = float2(0.0f), prod = float2(1.0f, 0.0f);
    float asum = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float a = cab(z[i]), a2 = a * a;
        float sc = fabs(S2) * (a2 * a2 + 1.0f) + cab(S1) * a * (a2 + 1.0f)
                 + fabs(S0 - p) * a2;
        if (!(cab(ob_D(z[i], S0, S1, S2, p)) <= OB_RTOL * sc)) return false;
        sum += z[i];
        prod = cm(prod, z[i]);
        asum += a;
    }
    return (cab(sum * S2 + S1) <= OB_VTOL * (asum * fabs(S2) + cab(S1)))
           && (cab(prod - float2(1.0f, 0.0f)) <= OB_VTOL * 10.0f);
}
// principal cube root
inline float2 ob_ccbrt(float2 a) {
    return cexpi(carg(a) * (1.0f / 3.0f)) * metal::precise::pow(cab(a), 1.0f / 3.0f);
}
// Seeds by Ferrari's closed form for D = S2 z^4 + S1 z^3 + (S0 - p) z^2
// + S1* z + S2 (monic: the constant term is 1). Depressed, z = y - b/4:
// y^4 + P y^2 + q y + r = (y^2 + P/2 + m)^2 - (s y - q / (2 s))^2 with
// s = sqrt(2 m) and m any root of the resolvent cubic
// m^3 + P m^2 + (P^2/4 - r) m - q^2/8, by Cardano. Two choices keep it
// well conditioned in float32: the larger-magnitude Cardano branch (no
// cancellation in -Q/2 +- disc) and the largest |m| of the three (keeps s
// away from 0). In float32 these are seeds, not roots -- the polish and
// the check in ob_roots make them roots -- and a double root's coincident
// seeds are nudged apart, which Aberth needs.
inline void ob_ferrari(float S0, float2 S1, float S2, float p, thread float2 *z) {
    float inv = 1.0f / S2;
    float2 b = S1 * inv, c = float2((S0 - p) * inv, 0.0f), d = cj(S1) * inv;
    float2 b2 = cm(b, b), b3 = cm(b2, b), b4 = cm(b2, b2);
    float2 P = c - b2 * (3.0f / 8.0f);
    float2 q = d - cm(b, c) * 0.5f + b3 * 0.125f;
    float2 r = float2(1.0f, 0.0f) - cm(b, d) * 0.25f + cm(b2, c) * (1.0f / 16.0f)
               - b4 * (3.0f / 256.0f);
    float2 cc = cm(P, P) * 0.25f - r, dd = -cm(q, q) * 0.125f;
    float2 P3 = cc - cm(P, P) * (1.0f / 3.0f);
    float2 Q3 = cm(cm(P, P), P) * (2.0f / 27.0f) - cm(P, cc) * (1.0f / 3.0f) + dd;
    float2 disc = csq(cm(Q3, Q3) * 0.25f + cm(cm(P3, P3), P3) * (1.0f / 27.0f));
    float2 bp = -Q3 * 0.5f + disc, bm = -Q3 * 0.5f - disc;
    float2 u = ob_ccbrt((ca2(bp) >= ca2(bm)) ? bp : bm);
    const float2 w = float2(-0.5f, 0.86602540f);          // e^{2 pi i / 3}
    float2 m = -P * (1.0f / 3.0f);
    float mbest = -1.0f;
    for (int k = 0; k < 3; ++k) {
        float2 uk = (k == 0) ? u : ((k == 1) ? cm(u, w) : cm(u, cj(w)));
        float2 mk = ((ca2(uk) > 0.0f) ? uk - cdiv(P3, uk * 3.0f) : float2(0.0f))
                    - P * (1.0f / 3.0f);
        if (ca2(mk) > mbest) { mbest = ca2(mk); m = mk; }
    }
    float2 sq = csq(m * 2.0f);
    float2 qs = (ca2(sq) > 0.0f) ? cdiv(q * 2.0f, sq) : float2(0.0f);
    float2 t = -P * 2.0f - m * 2.0f;
    float2 sp = csq(t - qs), sm = csq(t + qs);
    float2 off = b * 0.25f;
    z[0] = (sq + sp) * 0.5f - off;
    z[1] = (sq - sp) * 0.5f - off;
    z[2] = (sm - sq) * 0.5f - off;
    z[3] = -(sq + sm) * 0.5f - off;
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j)
            if (ca2(z[i] - z[j]) <= 1e-10f * (1.0f + ca2(z[i])))
                z[j] += float2(1e-3f, 1e-3f) * (1.0f + cab(z[i]));
}
// One quartic's four roots, two ways. ob_solve picks one per point, from
// its geometry (the ratio |S2| / |S1| is the same for the limb crossings
// and every pole level):
//
// * ob_roots_ferrari: Ferrari seeds, Aberth and OB_NEWTON Newton steps,
//   the residual + Vieta check, and the QR reseeding only if that fails.
//   Every quartic of the point is solved this way, independently -- the
//   closed form is cheaper than the QR, and cheaper than polishing from a
//   neighbouring level's roots, which often failed the check.
// * ob_roots_qr / ob_roots_warm: the balanced QR (as oblate._qr_seeds) for
//   the point's first quartic, the others warm-started from the level
//   before, exactly as without Ferrari. Taken when |S2| < OB_FERRARI |S1|:
//   a nearly circular planet (S2 ~ A^2 f / 2), where Ferrari's division by
//   S2 makes its depressed coefficients cancel catastrophically in float32
//   (measured: its polished roots match the QR's for |S2|/|S1| >= 1e-3
//   and fail below 3e-4), while the balanced QR is indifferent to it.
inline void ob_roots_qr(float S0, float2 S1, float S2, float p, thread float2 *z) {
    ob_qr_seeds(S0, S1, S2, p, z);
    ob_aberth(S0, S1, S2, p, z, 2);
}
// z holds a neighbouring level's roots (the quartics differ only in their
// z^2 coefficient): Aberth from there, QR if that fails the check
inline void ob_roots_warm(float S0, float2 S1, float S2, float p,
                          thread float2 *z) {
    float2 w[4] = {z[0], z[1], z[2], z[3]};
    ob_aberth(S0, S1, S2, p, w, 2);
    if (ob_good(w, S0, S1, S2, p)) {
        for (int i = 0; i < 4; ++i) z[i] = w[i];
    } else {
        ob_roots_qr(S0, S1, S2, p, z);
    }
}
inline void ob_roots_ferrari(float S0, float2 S1, float S2, float p,
                             thread float2 *z) {
    ob_ferrari(S0, S1, S2, p, z);
    ob_aberth(S0, S1, S2, p, z, OB_NEWTON);
    if (ob_good(z, S0, S1, S2, p)) return;
    ob_qr_seeds(S0, S1, S2, p, z);
    ob_aberth(S0, S1, S2, p, z, OB_NEWTON);
}
inline bool ob_use_ferrari(float2 S1, float S2) {
    return fabs(S2) >= OB_FERRARI * cab(S1);
}

// ---------------- crossings and arcs (oblate._crossings, _arcs) ----------
inline void ob_g_dg(float phi, float x0, float y0, float a, float b,
                    thread float *g, thread float *dg) {
    float s = metal::precise::sin(phi), c = metal::precise::cos(phi);
    float x = x0 + a * c, y = y0 + b * s;
    *g = x * x + y * y - 1.0f;
    *dg = 2.0f * (-x * a * s + y * b * c);
}
inline int ob_crossings(float x0, float y0, float a, float b, bool fer,
                        thread float *pa, thread float *pb, thread float2 *z) {
    float S0 = x0 * x0 + y0 * y0 + 0.5f * (a * a + b * b);
    float2 S1 = float2(a * x0, -(b * y0));
    float S2 = 0.25f * (a * a - b * b);
    if (fer) ob_roots_ferrari(S0, S1, S2, 1.0f, z);
    else     ob_roots_qr(S0, S1, S2, 1.0f, z);
    float sc = 1.0f + (fabs(x0) + a) * (fabs(x0) + a)
                    + (fabs(y0) + b) * (fabs(y0) + b);
    float phis[4]; bool valid[4];
    for (int i = 0; i < 4; ++i) {
        bool cand = fabs(cab(z[i]) - 1.0f) < OB_ZTOL;
        float phi = cand ? carg(z[i]) : 0.0f;
        float g, dg;
        ob_g_dg(phi, x0, y0, a, b, &g, &dg);
        for (int it = 0; it < 3; ++it) {
            float trial = phi - ((fabs(dg) > 0.0f) ? g / dg : 0.0f);
            float gt, dgt;
            ob_g_dg(trial, x0, y0, a, b, &gt, &dgt);
            if (fabs(gt) < fabs(g)) { phi = trial; g = gt; dg = dgt; }
        }
        phis[i] = ob_mod2pi(phi);
        valid[i] = cand && (fabs(g) <= OB_GTOL * sc);
    }
    bool drop[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            float d = fabs(ob_mod2pi(phis[i] - phis[j] + MP_PI) - MP_PI);
            if (valid[i] && valid[j] && d < OB_PAIRTOL) {
                drop[i] = true; drop[j] = true;
            }
        }
    int cnt = 0;
    float k0 = INFINITY, k1 = INFINITY;
    for (int i = 0; i < 4; ++i) {
        if (!valid[i] || drop[i]) continue;
        ++cnt;
        float v = phis[i];
        if (v < k0) { k1 = k0; k0 = v; } else if (v < k1) { k1 = v; }
    }
    *pa = k0; *pb = k1;
    return cnt;
}
inline void ob_arcs(float x0, float y0, float a, float b, float pa, float pb,
                    thread float *lo, thread float *hi, thread float *dth) {
    // oblate._arcs: no decision rests on a point near a crossing
    bool long_first = (pb - pa) >= MP_PI;
    float mid = long_first ? 0.5f * (pa + pb) : 0.5f * (pb + pa + MP_TWO_PI);
    float xm = x0 + a * metal::precise::cos(mid);
    float ym = y0 + b * metal::precise::sin(mid);
    bool mid_in = xm * xm + ym * ym < 1.0f;
    bool first = long_first ? mid_in : !mid_in;
    *lo = first ? pa : pb;
    *hi = first ? pb : pa + MP_TWO_PI;
    float ta = ob_mod2pi(metal::precise::atan2(y0 + b * metal::precise::sin(pa),
                                               x0 + a * metal::precise::cos(pa)));
    float tb = ob_mod2pi(metal::precise::atan2(y0 + b * metal::precise::sin(pb),
                                               x0 + a * metal::precise::cos(pb)));
    float dt = fabs(ta - tb);
    *dth = min(dt, MP_TWO_PI - dt);
}

// the frozen part of one point (everything the graph stop-gradients)
struct ob_frozen {
    int regime;                      // 0 none, 1 inside, 2 partial
    float lo, hi, dth;
    float2 z[HYB_K * 4];             // each pole level's roots
    int pj[HYB_K * 2], pl[HYB_K * 2];
    bool pg[HYB_K * 2];              // near-double pairs, two per pole
};

constant int OB_PJ[6] = {0, 0, 0, 1, 1, 2};
constant int OB_PL[6] = {1, 2, 3, 2, 3, 3};

inline void ob_pairs(thread const float2 *z0, float lo, float hi,
                     thread int *pj, thread int *pl, thread bool *pg) {
    float2 w1 = cexpi(lo), w2 = cexpi(hi);
    bool used[4] = {false, false, false, false};
    for (int round = 0; round < 2; ++round) {
        int best = 0;
        float bsc = INFINITY;
        for (int q = 0; q < 6; ++q) {
            int j = OB_PJ[q], l = OB_PL[q];
            float score = INFINITY;
            if (!used[j] && !used[l]) {
                float2 dz = z0[j] - z0[l];
                float Dl = cab(cm(dz, dz) * 0.25f);
                float2 c = (z0[j] + z0[l]) * 0.5f;
                float ang = ob_mod2pi(carg(c));
                bool on = (ang >= lo && ang <= hi)
                          || (ang + MP_TWO_PI >= lo && ang + MP_TWO_PI <= hi);
                float d_end = min(cab(w1 - c), cab(w2 - c));
                float d = on ? fabs(cab(c) - 1.0f) : d_end;
                score = Dl / max(d * d, 1e-30f);
            }
            if (score < bsc) { bsc = score; best = q; }
        }
        bool good = bsc <= OB_PAIRRATIO;
        pj[round] = OB_PJ[best];
        pl[round] = OB_PL[best];
        pg[round] = good;
        if (good) { used[OB_PJ[best]] = true; used[OB_PL[best]] = true; }
    }
}

// the regime, crossings, arcs, roots and pairs (no f < f_sw here)
inline void ob_solve(float x0, float y0, float A, float B,
                     thread ob_frozen &fz) {
    fz.regime = 0;
    fz.lo = 0.0f; fz.hi = 0.0f; fz.dth = 0.0f;
    float d = metal::precise::sqrt(x0 * x0 + y0 * y0);
    if (d - A >= 1.0f) return;
    float S0 = x0 * x0 + y0 * y0 + 0.5f * (A * A + B * B);
    float2 S1 = float2(A * x0, -(B * y0));
    float S2 = 0.25f * (A * A - B * B);
    bool fer = ob_use_ferrari(S1, S2);
    float2 zprev[4];
    bool have = false;                 // zprev holds the crossing roots
    if (d + A < 1.0f) {
        fz.regime = 1;
    } else {
        float pa, pb;
        int cnt = ob_crossings(x0, y0, A, B, fer, &pa, &pb, zprev);
        have = true;
        if (cnt == 2) {
            fz.regime = 2;
            ob_arcs(x0, y0, A, B, pa, pb, &fz.lo, &fz.hi, &fz.dth);
        } else if (d < 1.0f) {
            fz.regime = 1;
        } else {
            return;
        }
    }
    for (int k = 0; k < HYB_K; ++k) {
        thread float2 *zk = &fz.z[4 * k];
        float pk = 1.0f + HYB_POLE[k];
        if (fer) {
            ob_roots_ferrari(S0, S1, S2, pk, zk);   // each level on its own
        } else if (k == 0 && !have) {
            ob_roots_qr(S0, S1, S2, pk, zk);
        } else {                                    // from the level before
            thread const float2 *src = (k == 0) ? zprev : &fz.z[4 * (k - 1)];
            for (int i = 0; i < 4; ++i) zk[i] = src[i];
            ob_roots_warm(S0, S1, S2, pk, zk);
        }
        if (fz.regime == 2)
            ob_pairs(&fz.z[4 * k], fz.lo, fz.hi, &fz.pj[2 * k], &fz.pl[2 * k],
                     &fz.pg[2 * k]);
    }
}

// ============================ live evaluation ============================
// e^{i t} for the live evaluation: always precise (the solve above may be
// built with fast transcendentals; nothing it computes feeds a derivative
// except through the polished, live-stepped quantities below)
inline float2 cexpi_live(float t) {
    return float2(metal::precise::cos(t), metal::precise::sin(t));
}

template <typename T>
inline cx<T> ob_Dt(cx<T> z, T S0, cx<T> S1, T S2, float p) {
    cx<T> t = c_sc(z, S2) + S1;
    t = t * z + c_real(S0 - p);
    t = t * z + c_conj(S1);
    return t * z + c_real(S2);
}
template <typename T>
inline cx<T> ob_dDt(cx<T> z, T S0, cx<T> S1, T S2, float p) {
    cx<T> t = c_sc(z, 4.0f * S2) + c_scf(S1, 3.0f);
    t = t * z + c_real(2.0f * (S0 - p));
    return t * z + c_conj(S1);
}
template <typename T>
inline cx<T> ob_Nt(cx<T> z, T K0, cx<T> K1) {
    return c_conj(K1) + c_sc(z, K0) + K1 * (z * z);
}
// one Newton step from frozen z0 with live coefficients (implicit derivative)
template <typename T>
inline cx<T> ob_live(float2 z0, T S0, cx<T> S1, T S2, float p) {
    cx<T> z = c_const<T>(z0);
    cx<T> d = ob_dDt(z, S0, S1, S2, p);
    if (ca2(c_val(d)) == 0.0f) d = c_const<T>(float2(1.0f, 0.0f));
    return z - ob_Dt(z, S0, S1, S2, p) / d;
}
// continuous change of log(e^{i phi} - z) over [lo, hi] (oblate._dlog)
template <typename T>
inline cx<T> ob_dlog(cx<T> z, float lo, float hi, bool inner, float2 w1, float2 w2) {
    cx<T> W1 = c_const<T>(w1), W2 = c_const<T>(w2);
    T dm = c_logabs(W2 - z) - c_logabs(W1 - z);
    T di;
    cx<T> one = c_const<T>(float2(1.0f, 0.0f));
    if (inner) {
        di = (hi - lo) + c_arg(one - z / W2) - c_arg(one - z / W1);
    } else {
        di = c_arg(one - W2 / z) - c_arg(one - W1 / z);
    }
    return cx<T>(dm, di);
}
template <typename T>
inline cx<T> ob_J(cx<T> u, cx<T> Delta) {
    cx<T> x = Delta / (u * u);
    cx<T> acc = c_const<T>(float2(0.0f));
    for (int k = OB_NSERIES - 1; k >= 0; --k)
        acc = acc * x + c_const<T>(float2(1.0f / (float)(2 * k + 1), 0.0f));
    return -(acc / u);
}
// one Newton step on the remainder of D mod (z^2 - sigma z + pi), the
// Jacobian frozen (oblate._bairstow)
template <typename T>
inline void ob_bairstow(thread const cx<T> *dc, float2 sig0, float2 pi0,
                        thread cx<T> *sig, thread cx<T> *pi_) {
    float2 al = float2(0.0f), be = float2(1.0f, 0.0f);
    float2 das = float2(0.0f), dbs = float2(0.0f);
    float2 dap = float2(0.0f), dbp = float2(0.0f);
    cx<T> r1 = dc[0] * c_const<T>(al), r0 = dc[0] * c_const<T>(be);
    float2 J11 = float2(0.0f), J12 = float2(0.0f);
    float2 J21 = float2(0.0f), J22 = float2(0.0f);
    for (int k = 1; k < 5; ++k) {
        float2 nal = cm(al, sig0) + be, nbe = -cm(al, pi0);
        float2 ndas = cm(das, sig0) + al + dbs, ndbs = -cm(das, pi0);
        float2 ndap = cm(dap, sig0) + dbp, ndbp = -cm(dap, pi0) - al;
        al = nal; be = nbe; das = ndas; dbs = ndbs; dap = ndap; dbp = ndbp;
        r1 = r1 + dc[k] * c_const<T>(al);
        r0 = r0 + dc[k] * c_const<T>(be);
        float2 dk = c_val(dc[k]);
        J11 += cm(dk, das); J12 += cm(dk, dap);
        J21 += cm(dk, dbs); J22 += cm(dk, dbp);
    }
    float2 det = cm(J11, J22) - cm(J12, J21);
    if (ca2(det) == 0.0f) det = float2(1.0f, 0.0f);
    cx<T> Det = c_const<T>(det);
    *sig = c_const<T>(sig0)
           - (c_const<T>(J22) * r1 - c_const<T>(J12) * r0) / Det;
    *pi_ = c_const<T>(pi0)
           - (-(c_const<T>(J21) * r1) + c_const<T>(J11) * r0) / Det;
}

// the frozen (sigma, pi) of a near-double pair, polished by detached
// Bairstow steps: the live step below is then taken at convergence, so its
// derivative is the implicit one however roughly the pair was located
// (warm-started roots converge only linearly onto a near-double pair)
template <typename T>
inline void ob_pair_polish(thread const cx<T> *dc, thread float2 *sig0,
                           thread float2 *pi0) {
    cx<float> d[5];
    for (int k = 0; k < 5; ++k) {
        float2 v = c_val(dc[k]);
        d[k] = cx<float>(v.x, v.y);
    }
    for (int it = 0; it < OB_PAIRPOLISH; ++it) {
        cx<float> s, q;
        ob_bairstow(d, *sig0, *pi0, &s, &q);
        *sig0 = float2(s.re, s.im);
        *pi0 = float2(q.re, q.im);
    }
}

// sum of N/D' over the roots of the quadratic factor (sigma, pi) of D
// (oblate._pair_sum)
template <typename T>
inline cx<T> ob_pair_sum(T S0, cx<T> S1, T S2, T K0, cx<T> K1, float p,
                         float2 sig0, float2 pi0) {
    cx<T> dc[5] = {c_real(S2), c_conj(S1), c_real(S0 - p), S1, c_real(S2)};
    ob_pair_polish(dc, &sig0, &pi0);
    cx<T> sig, pi_;
    ob_bairstow(dc, sig0, pi0, &sig, &pi_);
    cx<T> Q2 = dc[0];
    cx<T> Q1 = S1 + sig * Q2;
    cx<T> Q0 = sig * Q1 + c_real(S0 - p) - pi_ * Q2;
    cx<T> aN = K1 * sig + c_real(K0);
    cx<T> bN = c_conj(K1) - K1 * pi_;
    cx<T> aQ = Q2 * sig + Q1;
    cx<T> bQ = Q0 - Q2 * pi_;
    cx<T> den = aQ * aQ * pi_ + aQ * bQ * sig + bQ * bQ;
    if (ca2(c_val(den)) == 0.0f) den = c_const<T>(float2(1.0f, 0.0f));
    return (aN * bQ - bN * aQ) / den;
}

// the occulted flux of each generator, [mu^0, mu^2, mu^4, P_k...]
template <typename T>
inline void ob_eval(T x0, T y0, T A, T B, thread const ob_frozen &fz,
                    float x0f, float y0f, float Af, float Bf,
                    thread T *occ) {
    for (int c = 0; c < HYB_NGEN; ++c) occ[c] = T(0.0f);
    if (fz.regime == 0) return;
    T S0 = x0 * x0 + y0 * y0 + 0.5f * (A * A + B * B);
    cx<T> S1 = cx<T>(A * x0, -(B * y0));
    T S2 = 0.25f * (A * A - B * B);
    T K0 = A * B;
    cx<T> K1 = cx<T>(0.5f * (B * x0), -0.5f * (A * y0));

    // Fourier coefficients of s^p K (p = 0, 1, 2), non-negative m:
    // c^(p+1)_m = sum_j sigma_j c^(p)_{m-j}, sigma = (S2, S1*, S0, S1, S2)
    cx<T> sg[5] = {c_real(S2), c_conj(S1), c_real(S0), S1, c_real(S2)};
    cx<T> c0[2] = {c_real(K0), K1};
    cx<T> c1[4], c2[6];
    for (int m = 0; m < 4; ++m) {
        cx<T> acc = c_const<T>(float2(0.0f));
        for (int j = -2; j <= 2; ++j) {
            int k = m - j;
            if (k < -1 || k > 1) continue;
            cx<T> v = (k >= 0) ? c0[k] : c_conj(c0[-k]);
            acc = acc + sg[j + 2] * v;
        }
        c1[m] = acc;
    }
    for (int m = 0; m < 6; ++m) {
        cx<T> acc = c_const<T>(float2(0.0f));
        for (int j = -2; j <= 2; ++j) {
            int k = m - j;
            if (k < -3 || k > 3) continue;
            cx<T> v = (k >= 0) ? c1[k] : c_conj(c1[-k]);
            acc = acc + sg[j + 2] * v;
        }
        c2[m] = acc;
    }
    // h_n(s) = sum_p alpha[n][p] s^p
    const float al[3][3] = {{0.5f, 0.0f, 0.0f}, {0.5f, -0.25f, 0.0f},
                            {0.5f, -0.5f, 1.0f / 6.0f}};

    if (fz.regime == 1) {
        // the whole ellipse: 2 pi Re q_n0; each pole -(pi/p) Re sum_in N/D'
        T I[3] = {c0[0].re, c1[0].re, c2[0].re};
        for (int n = 0; n < 3; ++n) {
            T acc = T(0.0f);
            for (int p = 0; p <= n; ++p) acc = acc + al[n][p] * I[p];
            occ[n] = MP_TWO_PI * acc;
        }
        for (int k = 0; k < HYB_K; ++k) {
            float p = 1.0f + HYB_POLE[k];
            // exactly two roots inside the unit disc: one quadratic factor
            float2 sig0 = float2(0.0f), pi0 = float2(1.0f, 0.0f);
            for (int q = 0; q < 4; ++q) {
                float2 zf = fz.z[4 * k + q];
                if (cab(zf) < 1.0f) { sig0 += zf; pi0 = cm(pi0, zf); }
            }
            occ[3 + k] = (-MP_PI / p)
                         * ob_pair_sum(S0, S1, S2, K0, K1, p, sig0, pi0).re;
        }
        return;
    }

    // ---- partial: one ellipse arc [lo, hi], one star arc dth ----
    float lo = fz.lo, hi = fz.hi;
    float mid = 0.5f * (lo + hi), hlf = 0.5f * (hi - lo);
    // corner term: zero value, the frozen endpoints' motion as derivative
    T corner;
    {
        float cl = metal::precise::cos(lo), sl = metal::precise::sin(lo);
        float ch = metal::precise::cos(hi), sh = metal::precise::sin(hi);
        T vlo = (x0f + Af * cl) * (y0 + B * sl) - (y0f + Bf * sl) * (x0 + A * cl);
        T vhi = (x0f + Af * ch) * (y0 + B * sh) - (y0f + Bf * sh) * (x0 + A * ch);
        T v = vlo - vhi;
        corner = v - t_nograd(v);
    }
    T star = fz.dth + corner;
    // E_p = Re c_0 (hi - lo) + sum_m (4/m) Re(c_m e^{i m mid}) sin(m half)
    T E[3];
    for (int p = 0; p < 3; ++p) {
        int mmax = 2 * p + 1;
        T acc = ((p == 0) ? c0[0].re : ((p == 1) ? c1[0].re : c2[0].re)) * (hi - lo);
        for (int m = 1; m <= mmax; ++m) {
            cx<T> cm_ = (p == 0) ? c0[m] : ((p == 1) ? c1[m] : c2[m]);
            float2 em = cexpi_live((float)m * mid);
            float sm = metal::precise::sin((float)m * hlf);
            acc = acc + (4.0f / (float)m) * sm * (cm_.re * em.x - cm_.im * em.y);
        }
        E[p] = acc;
    }
    for (int n = 0; n < 3; ++n) {
        T acc = T(0.0f);
        for (int p = 0; p <= n; ++p) acc = acc + al[n][p] * E[p];
        occ[n] = acc + star / (2.0f * ((float)n + 1.0f));
    }

    float2 w1 = cexpi_live(lo), w2 = cexpi_live(hi);
    for (int k = 0; k < HYB_K; ++k) {
        float ep = HYB_POLE[k];
        float p = 1.0f + ep;
        thread const float2 *z0 = &fz.z[4 * k];
        bool used[4] = {false, false, false, false};
        for (int r = 0; r < 2; ++r)
            if (fz.pg[2 * k + r]) {
                used[fz.pj[2 * k + r]] = true;
                used[fz.pl[2 * k + r]] = true;
            }
        cx<T> ell = c_const<T>(float2(0.0f));
        // isolated roots: live Newton step, residue, continued log
        for (int q = 0; q < 4; ++q) {
            if (used[q]) continue;
            if (cab(z0[q]) > OB_RECIP) {
                // an outer root, taken through its partner w = 1/conj(z)
                // inside the disc (N and D are self-reciprocal):
                // N/D'(z) = -conj(N/D'(w)), and W/z = W conj(w). More
                // accurate than z itself, and for a nearly circular
                // planet (|z| ~ 2/(A f)) z's live tangents overflow fp32.
                float m = cab(z0[q]);
                float2 wf = (z0[q] / m) / m;
                float S0f = t_val(S0), S2f = t_val(S2);
                float2 S1f = c_val(S1);
                for (int it = 0; it < 2; ++it)
                    wf = wf - cdiv(ob_D(wf, S0f, S1f, S2f, p),
                                   ob_dD(wf, S0f, S1f, S2f, p));
                cx<T> w = ob_live(wf, S0, S1, S2, p);
                cx<T> dDw = ob_dDt(w, S0, S1, S2, p);
                if (ca2(c_val(dDw)) == 0.0f) continue;
                cx<T> R = -c_i(c_conj(ob_Nt(w, K0, K1) / dDw));
                cx<T> one = c_const<T>(float2(1.0f, 0.0f));
                cx<T> a2 = one - c_const<T>(w2) * c_conj(w);
                cx<T> a1 = one - c_const<T>(w1) * c_conj(w);
                ell = ell + R * cx<T>(c_logabs(a2) - c_logabs(a1),
                                      c_arg(a2) - c_arg(a1));
                continue;
            }
            cx<T> z = ob_live(z0[q], S0, S1, S2, p);
            cx<T> dD = ob_dDt(z, S0, S1, S2, p);
            if (ca2(c_val(dD)) == 0.0f) continue;
            cx<T> R = -(ob_Nt(z, K0, K1) / c_i(dD));
            ell = ell + R * ob_dlog(z, lo, hi, cab(z0[q]) < 1.0f, w1, w2);
        }
        // near-double pairs as one quadratic factor (sigma, pi)
        cx<T> dc[5] = {c_real(S2), c_conj(S1), c_real(S0 - p), S1, c_real(S2)};
        for (int r = 0; r < 2; ++r) {
            if (!fz.pg[2 * k + r]) continue;
            float2 z1 = z0[fz.pj[2 * k + r]], z2 = z0[fz.pl[2 * k + r]];
            float2 sig0 = z1 + z2, pi0 = cm(z1, z2);
            ob_pair_polish(dc, &sig0, &pi0);
            cx<T> sig, pi_;
            ob_bairstow(dc, sig0, pi0, &sig, &pi_);
            cx<T> Q2 = dc[0];
            cx<T> Q1 = S1 + sig * Q2;
            cx<T> Q0 = sig * Q1 + c_real(S0 - p) - pi_ * Q2;
            cx<T> aN = K1 * sig + c_real(K0);
            cx<T> bN = c_conj(K1) - K1 * pi_;
            cx<T> aQ = Q2 * sig + Q1;
            cx<T> bQ = Q0 - Q2 * pi_;
            cx<T> den = aQ * aQ * pi_ + aQ * bQ * sig + bQ * bQ;
            if (ca2(c_val(den)) == 0.0f) den = c_const<T>(float2(1.0f, 0.0f));
            cx<T> Acoef = c_i((aN * bQ - bN * aQ) / den);
            cx<T> Ccoef = c_scf(c_i((c_scf(aN * aQ * pi_, 2.0f)
                                     + (aN * bQ + bN * aQ) * sig
                                     + c_scf(bN * bQ, 2.0f)) / den), 0.5f);
            cx<T> W1 = c_const<T>(w1), W2 = c_const<T>(w2);
            cx<T> qh = W2 * W2 - sig * W2 + pi_;
            cx<T> ql = W1 * W1 - sig * W1 + pi_;
            T darg = c_arg(qh / ql);
            // the branch of the pair's log: frozen, from the roots' own
            // continued logs (oblate._pole_arc)
            float rough = t_val(ob_dlog(c_const<float>(z1), lo, hi,
                                        cab(z1) < 1.0f, w1, w2).im)
                        + t_val(ob_dlog(c_const<float>(z2), lo, hi,
                                        cab(z2) < 1.0f, w1, w2).im);
            float wind = metal::rint((rough - t_val(darg)) / MP_TWO_PI);
            cx<T> LQ = cx<T>(c_logabs(qh) - c_logabs(ql), darg + MP_TWO_PI * wind);
            cx<T> Delta = c_scf(sig * sig, 0.25f) - pi_;
            cx<T> c = c_scf(sig, 0.5f);
            cx<T> Jd = ob_J(W2 - c, Delta) - ob_J(W1 - c, Delta);
            ell = ell + c_scf(Acoef * LQ, 0.5f) + Ccoef * Jd;
        }
        occ[3 + k] = ell.re / (2.0f * p) + star / (2.0f * p * ep);
    }
}

// ======================= shape columns and partials =======================
// B = [E0, T_1..T_NW] (deviation form, as hybrid.shape_cols) of an oblate
// planet at sky (X, Y), from the occulted generators.
inline void ob_shape(thread const float *gen, thread float *Bc) {
    Bc[0] = -gen[0];
    for (int j = 0; j < HYB_NW; ++j) {
        float b = 0.0f;
        for (int c = 0; c < HYB_NGEN; ++c) b += HYB_SMAT[j * HYB_NGEN + c] * gen[c];
        Bc[j + 1] = -b;
    }
}

inline void ob_cols(float X, float Y, float r, float fl, float cth, float sth,
                    float sqf, thread float *Bc) {
    if (fl < OB_FSW) {
        float z = metal::precise::sqrt(max(X * X + Y * Y, KITE_FLOOR));
        mp_hyb_cols(z, r, Bc);
        return;
    }
    float x0 = X * cth + Y * sth, y0 = -X * sth + Y * cth;
    float A = r / sqf, B = r * sqf;
    ob_frozen fz;
    ob_solve(x0, y0, A, B, fz);
    float gen[HYB_NGEN];
    ob_eval<float>(x0, y0, A, B, fz, x0, y0, A, B, gen);
    ob_shape(gen, Bc);
}

// wct . B and its gradient g = d/d(X, Y, r, f, theta); B returned too
inline void ob_cols_bd(float X, float Y, float r, float fl, float cth,
                       float sth, float sqf, thread const float *wct,
                       thread float *Bc, thread float *g) {
    for (int c = 0; c < 5; ++c) g[c] = 0.0f;
    bool sph = fl < OB_FSW;
    if (sph) {
        float z2 = X * X + Y * Y;
        float z = metal::precise::sqrt(max(z2, KITE_FLOOR));
        float Bz[HYB_NCOL], Br[HYB_NCOL];
        mp_hyb_cols_d(z, r, Bc, Bz, Br);
        float gz = 0.0f, fr = 0.0f;
        for (int c = 0; c < HYB_NCOL; ++c) { gz += wct[c] * Bz[c]; fr += wct[c] * Br[c]; }
        if (z2 > KITE_FLOOR) { g[0] = gz * X / z; g[1] = gz * Y / z; }
        g[2] = fr;
    }
    // the ellipse; below f_sw only for d/df, taken at f = f_sw (an O(f_sw)
    // bias): a sphere's light curve has a nonzero slope in f
    float sq = sph ? metal::precise::sqrt(1.0f - OB_FSW) : sqf;
    float x0 = X * cth + Y * sth, y0 = -X * sth + Y * cth;
    float A = r / sq, B = r * sq;
    ob_frozen fz;
    ob_solve(x0, y0, A, B, fz);
    dv gen[HYB_NGEN];
    ob_eval<dv>(dv(x0, float4(1.0f, 0.0f, 0.0f, 0.0f)),
                dv(y0, float4(0.0f, 1.0f, 0.0f, 0.0f)),
                dv(A, float4(0.0f, 0.0f, 1.0f, 0.0f)),
                dv(B, float4(0.0f, 0.0f, 0.0f, 1.0f)),
                fz, x0, y0, A, B, gen);
    // d(wct . B)/d(x0, y0, A, B): B = -[G_0, S G]
    float4 t = -wct[0] * gen[0].d;
    for (int j = 0; j < HYB_NW; ++j)
        for (int c = 0; c < HYB_NGEN; ++c)
            t -= (wct[j + 1] * HYB_SMAT[j * HYB_NGEN + c]) * gen[c].d;
    // chain: x0 = X c + Y s, y0 = -X s + Y c; A = r/sq, B = r sq
    float omf = sq * sq;
    g[3] = (t.z * A - t.w * B) / (2.0f * omf);
    if (sph) return;
    float gv[HYB_NGEN];
    for (int c = 0; c < HYB_NGEN; ++c) gv[c] = gen[c].v;
    ob_shape(gv, Bc);
    g[0] = t.x * cth - t.y * sth;
    g[1] = t.x * sth + t.y * cth;
    g[2] = t.z / sq + t.w * sq;
    g[4] = t.x * y0 - t.y * x0;
}
"""

_OB_LG_FN = r"""
// =============== an outline beyond the two-crossing domain ===============
// oblate._generator_cols_large per point: the ellipse cut at every limb
// crossing (up to four), each sub-arc inside the star integrated (even
// moments by their Fourier sums, or by Gauss-Legendre along the arc when
// the outline is larger than the star, where those cancel; poles by
// partial fractions) with its gradient-only corner terms, and each limb
// arc inside the ellipse as h(1) times its angle. Membership is read at
// three points of an arc, the reading farthest from its boundary
// (oblate._decisive), never near a crossing. Built only into the kernels
// of a planet that may leave the domain (metal_oblate._header(large=True)).
constant float OB_LG_SAMPLE[3] = {0.5f, 0.25f, 0.75f};
constant float OB_LG_AL[3][3] = {{0.5f, 0.0f, 0.0f}, {0.5f, -0.25f, 0.0f},
                                 {0.5f, -0.5f, 1.0f / 6.0f}};

inline void ob_lg_sort(thread float *v, int n) {
    for (int i = 1; i < n; ++i) {
        float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; --j; }
        v[j + 1] = key;
    }
}

// every limb crossing on the ellipse's parameter, sorted (oblate.
// _limb_candidates): candidates from D's roots at level 1, polished by
// guarded Newton, accepted on the residue, tangent pairs dropped together
inline int ob_lg_limb(float x0, float y0, float a, float b, thread float *ph) {
    float S0 = x0 * x0 + y0 * y0 + 0.5f * (a * a + b * b);
    float2 S1 = float2(a * x0, -(b * y0));
    float S2 = 0.25f * (a * a - b * b);
    float2 z[4];
    if (ob_use_ferrari(S1, S2)) ob_roots_ferrari(S0, S1, S2, 1.0f, z);
    else                        ob_roots_qr(S0, S1, S2, 1.0f, z);
    float sc = 1.0f + (fabs(x0) + a) * (fabs(x0) + a)
                    + (fabs(y0) + b) * (fabs(y0) + b);
    float phis[4]; bool valid[4];
    for (int i = 0; i < 4; ++i) {
        bool cand = fabs(cab(z[i]) - 1.0f) < OB_ZTOL;
        float phi = cand ? carg(z[i]) : 0.0f;
        float g, dg;
        ob_g_dg(phi, x0, y0, a, b, &g, &dg);
        for (int it = 0; it < 3; ++it) {
            float trial = phi - ((fabs(dg) > 0.0f) ? g / dg : 0.0f);
            float gt, dgt;
            ob_g_dg(trial, x0, y0, a, b, &gt, &dgt);
            if (fabs(gt) < fabs(g)) { phi = trial; g = gt; dg = dgt; }
        }
        phis[i] = ob_mod2pi(phi);
        valid[i] = cand && (fabs(g) <= OB_GTOL * sc);
    }
    bool drop[4] = {false, false, false, false};
    for (int i = 0; i < 4; ++i)
        for (int j = i + 1; j < 4; ++j) {
            float d = fabs(ob_mod2pi(phis[i] - phis[j] + MP_PI) - MP_PI);
            if (valid[i] && valid[j] && d < OB_PAIRTOL) { drop[i] = true; drop[j] = true; }
        }
    int cnt = 0;
    for (int i = 0; i < 4; ++i)
        if (valid[i] && !drop[i]) ph[cnt++] = phis[i];
    ob_lg_sort(ph, cnt);
    return cnt;
}

// the detached part of one point
struct ob_lg_fz {
    bool on;                         // the outline can reach the star
    int n;                           // limb crossings
    float lp[4];                     // their parameters, sorted
    float2 z[HYB_K * 4];             // each pole level's roots
};

inline void ob_lg_solve(float x0, float y0, float A, float B,
                        thread ob_lg_fz &fz) {
    fz.n = 0;
    float d = metal::precise::sqrt(x0 * x0 + y0 * y0);
    fz.on = d - A < 1.0f;
    if (!fz.on) return;
    fz.n = ob_lg_limb(x0, y0, A, B, fz.lp);
    float S0 = x0 * x0 + y0 * y0 + 0.5f * (A * A + B * B);
    float2 S1 = float2(A * x0, -(B * y0));
    float S2 = 0.25f * (A * A - B * B);
    bool fer = ob_use_ferrari(S1, S2);
    for (int k = 0; k < HYB_K; ++k) {
        thread float2 *zk = &fz.z[4 * k];
        float pk = 1.0f + HYB_POLE[k];
        if (fer || k == 0) {
            if (fer) ob_roots_ferrari(S0, S1, S2, pk, zk);
            else     ob_roots_qr(S0, S1, S2, pk, zk);
        } else {                                    // from the level before
            for (int i = 0; i < 4; ++i) zk[i] = fz.z[4 * (k - 1) + i];
            ob_roots_warm(S0, S1, S2, pk, zk);
        }
    }
}

// one arc's generator integrals [mu^0, mu^2, mu^4, P_k...] (the oblate
// partial branch without the star term; metal_rings.rg_arc for one
// non-circular outline, its large-outline form always in)
template <typename T>
inline void ob_lg_arc(T x0, T y0, T A, T S0, cx<T> S1, T S2, T K0, cx<T> K1,
                      thread const cx<T> *c0, thread const cx<T> *c1,
                      thread const cx<T> *c2, thread const float2 *zall,
                      float lo, float hi, thread T *out) {
    float mid = 0.5f * (lo + hi), hlf = 0.5f * (hi - lo);
    T E[3];
    if (t_val(A) > 1.0f) {
        // Gauss-Legendre along the arc (oblate._even_arc_gl): every factor
        // of order 1 on an arc on the star, B from K0 = A B
        const float gx[16] = {-9.894009350e-01f, -9.445750231e-01f, -8.656312024e-01f, -7.554044084e-01f, -6.178762444e-01f, -4.580167777e-01f, -2.816035508e-01f, -9.501250984e-02f, 9.501250984e-02f, 2.816035508e-01f, 4.580167777e-01f, 6.178762444e-01f, 7.554044084e-01f, 8.656312024e-01f, 9.445750231e-01f, 9.894009350e-01f};
        const float gw[16] = {2.715245941e-02f, 6.225352394e-02f, 9.515851168e-02f, 1.246289713e-01f, 1.495959888e-01f, 1.691565194e-01f, 1.826034150e-01f, 1.894506105e-01f, 1.894506105e-01f, 1.826034150e-01f, 1.691565194e-01f, 1.495959888e-01f, 1.246289713e-01f, 9.515851168e-02f, 6.225352394e-02f, 2.715245941e-02f};
        T Bq = K0 / A;
        for (int p = 0; p < 3; ++p) E[p] = T(0.0f);
        for (int j = 0; j < 16; ++j) {
            float ph = lo + hlf * (1.0f + gx[j]);
            float sq = metal::precise::sin(ph), cq = metal::precise::cos(ph);
            T x = x0 + A * cq, y = y0 + Bq * sq;
            T sv = x * x + y * y;
            T wK = (hlf * gw[j]) * (x * (Bq * cq) + y * (A * sq));
            E[0] = E[0] + wK;
            E[1] = E[1] + wK * sv;
            E[2] = E[2] + wK * sv * sv;
        }
    } else {
        for (int p = 0; p < 3; ++p) {
            int mmax = 2 * p + 1;
            T acc = ((p == 0) ? c0[0].re : ((p == 1) ? c1[0].re : c2[0].re)) * (hi - lo);
            for (int m = 1; m <= mmax; ++m) {
                cx<T> cm_ = (p == 0) ? c0[m] : ((p == 1) ? c1[m] : c2[m]);
                float2 em = cexpi_live((float)m * mid);
                float sm = metal::precise::sin((float)m * hlf);
                acc = acc + (4.0f / (float)m) * sm * (cm_.re * em.x - cm_.im * em.y);
            }
            E[p] = acc;
        }
    }
    for (int n = 0; n < 3; ++n) {
        T acc = T(0.0f);
        for (int p = 0; p <= n; ++p) acc = acc + OB_LG_AL[n][p] * E[p];
        out[n] = acc;
    }
    float2 w1 = cexpi_live(lo), w2 = cexpi_live(hi);
    for (int k = 0; k < HYB_K; ++k) {
        float p = 1.0f + HYB_POLE[k];
        thread const float2 *z0 = &zall[4 * k];
        int pj[2], pl[2];
        bool pg[2];
        ob_pairs(z0, lo, hi, pj, pl, pg);
        bool used[4] = {false, false, false, false};
        for (int r = 0; r < 2; ++r)
            if (pg[r]) { used[pj[r]] = true; used[pl[r]] = true; }
        cx<T> ell = c_const<T>(float2(0.0f));
        for (int q = 0; q < 4; ++q) {
            if (used[q]) continue;
            if (cab(z0[q]) > OB_RECIP) {
                float m = cab(z0[q]);
                float2 wf = (z0[q] / m) / m;
                float S0f = t_val(S0), S2f = t_val(S2);
                float2 S1f = c_val(S1);
                for (int it = 0; it < 2; ++it)
                    wf = wf - cdiv(ob_D(wf, S0f, S1f, S2f, p),
                                   ob_dD(wf, S0f, S1f, S2f, p));
                cx<T> w = ob_live(wf, S0, S1, S2, p);
                cx<T> dDw = ob_dDt(w, S0, S1, S2, p);
                if (ca2(c_val(dDw)) == 0.0f) continue;
                cx<T> R = -c_i(c_conj(ob_Nt(w, K0, K1) / dDw));
                cx<T> one = c_const<T>(float2(1.0f, 0.0f));
                cx<T> a2 = one - c_const<T>(w2) * c_conj(w);
                cx<T> a1 = one - c_const<T>(w1) * c_conj(w);
                ell = ell + R * cx<T>(c_logabs(a2) - c_logabs(a1),
                                      c_arg(a2) - c_arg(a1));
                continue;
            }
            cx<T> z = ob_live(z0[q], S0, S1, S2, p);
            cx<T> dD = ob_dDt(z, S0, S1, S2, p);
            if (ca2(c_val(dD)) == 0.0f) continue;
            cx<T> R = -(ob_Nt(z, K0, K1) / c_i(dD));
            ell = ell + R * ob_dlog(z, lo, hi, cab(z0[q]) < 1.0f, w1, w2);
        }
        cx<T> dc[5] = {c_real(S2), c_conj(S1), c_real(S0 - p), S1, c_real(S2)};
        for (int r = 0; r < 2; ++r) {
            if (!pg[r]) continue;
            float2 z1 = z0[pj[r]], z2 = z0[pl[r]];
            float2 sig0 = z1 + z2, pi0 = cm(z1, z2);
            ob_pair_polish(dc, &sig0, &pi0);
            cx<T> sig, pi_;
            ob_bairstow(dc, sig0, pi0, &sig, &pi_);
            cx<T> Q2 = dc[0];
            cx<T> Q1 = S1 + sig * Q2;
            cx<T> Q0 = sig * Q1 + c_real(S0 - p) - pi_ * Q2;
            cx<T> aN = K1 * sig + c_real(K0);
            cx<T> bN = c_conj(K1) - K1 * pi_;
            cx<T> aQ = Q2 * sig + Q1;
            cx<T> bQ = Q0 - Q2 * pi_;
            cx<T> den = aQ * aQ * pi_ + aQ * bQ * sig + bQ * bQ;
            if (ca2(c_val(den)) == 0.0f) den = c_const<T>(float2(1.0f, 0.0f));
            cx<T> Acoef = c_i((aN * bQ - bN * aQ) / den);
            cx<T> Ccoef = c_scf(c_i((c_scf(aN * aQ * pi_, 2.0f)
                                     + (aN * bQ + bN * aQ) * sig
                                     + c_scf(bN * bQ, 2.0f)) / den), 0.5f);
            cx<T> W1 = c_const<T>(w1), W2 = c_const<T>(w2);
            cx<T> qh = W2 * W2 - sig * W2 + pi_;
            cx<T> ql = W1 * W1 - sig * W1 + pi_;
            T darg = c_arg(qh / ql);
            float rough = t_val(ob_dlog(c_const<float>(z1), lo, hi,
                                        cab(z1) < 1.0f, w1, w2).im)
                        + t_val(ob_dlog(c_const<float>(z2), lo, hi,
                                        cab(z2) < 1.0f, w1, w2).im);
            float wind = metal::rint((rough - t_val(darg)) / MP_TWO_PI);
            cx<T> LQ = cx<T>(c_logabs(qh) - c_logabs(ql), darg + MP_TWO_PI * wind);
            cx<T> Delta = c_scf(sig * sig, 0.25f) - pi_;
            cx<T> c = c_scf(sig, 0.5f);
            cx<T> Jd = ob_J(W2 - c, Delta) - ob_J(W1 - c, Delta);
            ell = ell + c_scf(Acoef * LQ, 0.5f) + Ccoef * Jd;
        }
        out[3 + k] = ell.re / (2.0f * p);
    }
}

// the arc's gradient-only corner terms, h(s) [C(lo) - C(hi)] per column
template <typename T>
inline void ob_lg_corner(T x0, T y0, T A, T B, float x0f, float y0f, float Af,
                         float Bf, float lo, float hi, thread T *out) {
    float cl = metal::precise::cos(lo), sl = metal::precise::sin(lo);
    float ch = metal::precise::cos(hi), sh = metal::precise::sin(hi);
    float xl = x0f + Af * cl, yl = y0f + Bf * sl;
    float xh = x0f + Af * ch, yh = y0f + Bf * sh;
    T vlo = xl * (y0 + B * sl) - yl * (x0 + A * cl);
    T vhi = xh * (y0 + B * sh) - yh * (x0 + A * ch);
    vlo = vlo - t_nograd(vlo);
    vhi = vhi - t_nograd(vhi);
    float slo = xl * xl + yl * yl, shi = xh * xh + yh * yh;
    for (int n = 0; n < 3; ++n) {
        float hl = 0.0f, hh = 0.0f;
        for (int p = n; p >= 0; --p) { hl = hl * slo + OB_LG_AL[n][p]; hh = hh * shi + OB_LG_AL[n][p]; }
        out[n] = hl * vlo - hh * vhi;
    }
    for (int k = 0; k < HYB_K; ++k) {
        float p = 1.0f + HYB_POLE[k];
        out[3 + k] = vlo / (2.0f * p * (p - slo)) - vhi / (2.0f * p * (p - shi));
    }
}

// the occulted generators of one point
template <typename T>
inline void ob_lg_eval(T x0, T y0, T A, T B, thread const ob_lg_fz &fz,
                       float x0f, float y0f, float Af, float Bf,
                       thread T *occ) {
    for (int c = 0; c < HYB_NGEN; ++c) occ[c] = T(0.0f);
    if (!fz.on) return;
    T S0 = x0 * x0 + y0 * y0 + 0.5f * (A * A + B * B);
    cx<T> S1 = cx<T>(A * x0, -(B * y0));
    T S2 = 0.25f * (A * A - B * B);
    T K0 = A * B;
    cx<T> K1 = cx<T>(0.5f * (B * x0), -0.5f * (A * y0));
    cx<T> sgm[5] = {c_real(S2), c_conj(S1), c_real(S0), S1, c_real(S2)};
    cx<T> c0[2] = {c_real(K0), K1};
    cx<T> c1[4], c2[6];
    for (int m = 0; m < 4; ++m) {
        cx<T> acc = c_const<T>(float2(0.0f));
        for (int j = -2; j <= 2; ++j) {
            int q = m - j;
            if (q < -1 || q > 1) continue;
            cx<T> v = (q >= 0) ? c0[q] : c_conj(c0[-q]);
            acc = acc + sgm[j + 2] * v;
        }
        c1[m] = acc;
    }
    for (int m = 0; m < 6; ++m) {
        cx<T> acc = c_const<T>(float2(0.0f));
        for (int j = -2; j <= 2; ++j) {
            int q = m - j;
            if (q < -3 || q > 3) continue;
            cx<T> v = (q >= 0) ? c1[q] : c_conj(c1[-q]);
            acc = acc + sgm[j + 2] * v;
        }
        c2[m] = acc;
    }
    int n = fz.n;
    int na = (n == 0) ? 1 : n;
    for (int i = 0; i < na; ++i) {
        float lo = (n == 0) ? 0.0f : fz.lp[i];
        float hi = (n == 0) ? MP_TWO_PI : ((i + 1 < n) ? fz.lp[i + 1] : fz.lp[0] + MP_TWO_PI);
        if (!(hi > lo)) continue;
        float mstar = 0.0f;
        for (int t = 0; t < 3; ++t) {
            float ang = lo + OB_LG_SAMPLE[t] * (hi - lo);
            float xs = x0f + Af * metal::precise::cos(ang);
            float ys = y0f + Bf * metal::precise::sin(ang);
            float m = 1.0f - (xs * xs + ys * ys);
            if (t == 0 || fabs(m) > fabs(mstar)) mstar = m;
        }
        if (!(mstar > 0.0f)) continue;
        T val[HYB_NGEN], cor[HYB_NGEN];
        ob_lg_arc(x0, y0, A, S0, S1, S2, K0, K1, c0, c1, c2, fz.z, lo, hi, val);
        ob_lg_corner(x0, y0, A, B, x0f, y0f, Af, Bf, lo, hi, cor);
        for (int c = 0; c < HYB_NGEN; ++c) occ[c] = occ[c] + val[c] + cor[c];
    }
    // the star's limb arcs inside the ellipse
    float th[4];
    for (int i = 0; i < n; ++i)
        th[i] = ob_mod2pi(metal::precise::atan2(
            y0f + Bf * metal::precise::sin(fz.lp[i]),
            x0f + Af * metal::precise::cos(fz.lp[i])));
    ob_lg_sort(th, n);
    for (int i = 0; i < na; ++i) {
        float lo = (n == 0) ? 0.0f : th[i];
        float hi = (n == 0) ? MP_TWO_PI : ((i + 1 < n) ? th[i + 1] : th[0] + MP_TWO_PI);
        if (!(hi > lo)) continue;
        float mk = 0.0f;
        for (int t = 0; t < 3; ++t) {
            float ang = lo + OB_LG_SAMPLE[t] * (hi - lo);
            float u = (metal::precise::cos(ang) - x0f) / Af;
            float v = (metal::precise::sin(ang) - y0f) / Bf;
            float m = 1.0f - (u * u + v * v);
            if (t == 0 || fabs(m) > fabs(mk)) mk = m;
        }
        if (!(mk > 0.0f)) continue;
        float dth = hi - lo;
        for (int c = 0; c < 3; ++c)
            occ[c] = occ[c] + dth / (2.0f * ((float)c + 1.0f));
        for (int k = 0; k < HYB_K; ++k)
            occ[3 + k] = occ[3 + k] + dth / (2.0f * (1.0f + HYB_POLE[k]) * HYB_POLE[k]);
    }
}
"""

_OB_CONST = {
    "OB_BALANCE": "4", "OB_SWEEP4": "6", "OB_SWEEP3": "5", "OB_ABERTH": "8",
    "OB_NSERIES": "18", "OB_ZTOL": "3e-3f", "OB_GTOL": "1e-5f",
    "OB_PAIRTOL": "1e-3f", "OB_PAIRRATIO": "0.1f", "OB_FSW": _f(_F_SW32),
    "OB_DEFL": "1.2e-7f", "OB_ATOL": "2.4e-7f", "OB_RTOL": "3e-5f",
    "OB_VTOL": "1e-4f", "OB_PAIRPOLISH": "2", "OB_NEWTON": "6", "OB_FERRARI": "3e-3f",
    "OB_RECIP": "2.0f",
}


#: the solve section (everything before the live evaluation) is built with
#: fast transcendentals: it only makes detached decisions and seeds, and
#: its outputs are polished (Newton, Bairstow) before anything is
#: differentiated. 20-35% of the kernel; the live part stays precise --
#: fast log/atan2 there cost 4% in gradients at pole tangencies.
_LIVE_SPLIT = "// ============================ live evaluation ============================"


_SPH_RETURN = "    if (sph) return;\n"
# A locked planet's sky angle turns with the phase, the inclination and the
# twist, so it needs an accurate d/dtheta at any f: ob_cols_bd leaves it at 0
# below f_sw (an oblate planet's fixed angle does not miss it), and just
# above, t.x y0 - t.y x0 cancels to its last few fp32 digits. To first order
# in f the ellipse's term is f beta(z) cos 2 psi, psi the centre's angle in
# the ellipse's frame, so d/df in a frame turned by 45 degrees is
# beta sin 2 psi and d/dtheta is 2 f times that: one more evaluation below
# _TRI_F1, where its O(f) error and the direct form's rounding meet.
_TRI_F1 = "1e-3f"
_G4_LINE = "    g[4] = t.x * y0 - t.y * x0;\n"
_TRI_G4_LINE = f"    g[4] = (fl < {_TRI_F1}) ? g4r : t.x * y0 - t.y * x0;\n"
_TRI_SPH_RETURN = """    float g4r = 0.0f;
    if (fl < TRI_F1) {
        float xr = 0.70710678f * (x0 + y0), yr = 0.70710678f * (y0 - x0);
        ob_frozen fzr;
        ob_solve(xr, yr, A, B, fzr);
        dv genr[HYB_NGEN];
        ob_eval<dv>(dv(xr, float4(1.0f, 0.0f, 0.0f, 0.0f)),
                    dv(yr, float4(0.0f, 1.0f, 0.0f, 0.0f)),
                    dv(A, float4(0.0f, 0.0f, 1.0f, 0.0f)),
                    dv(B, float4(0.0f, 0.0f, 0.0f, 1.0f)),
                    fzr, xr, yr, A, B, genr);
        float4 tr = -wct[0] * genr[0].d;
        for (int j = 0; j < HYB_NW; ++j)
            for (int c = 0; c < HYB_NGEN; ++c)
                tr -= (wct[j + 1] * HYB_SMAT[j * HYB_NGEN + c]) * genr[c].d;
        g4r = fl * (tr.z * A - tr.w * B) / omf;
    }
    if (sph) { g[4] = g4r; return; }
""".replace("TRI_F1", _TRI_F1)


def _ob_header(law, large=False) -> str:
    head, tail = _OB_FN.split(_LIVE_SPLIT)
    src = head.replace("metal::precise::", "metal::fast::") + _LIVE_SPLIT + tail
    for k, v in _OB_CONST.items():
        src = src.replace(k, v)
    assert "OB_" not in src.replace("ob_", "").replace("OB_PJ", "").replace(
        "OB_PL", ""), "unexpanded oblate constant"
    return _hyb_header(law, large) + M._subst(src)


# The general form's columns: ob_cols and ob_cols_bd, as the header holds
# them (a locked planet's d/dtheta below f_sw included), on the general
# form's solve and evaluation, whose signatures are ob_solve's and
# ob_eval's.
_COLS_START = "inline void ob_cols(float X"
_LG_RENAMES = (("inline void ob_cols(", "inline void ob_cols_lg("),
               ("inline void ob_cols_bd(", "inline void ob_cols_bd_lg("),
               ("ob_frozen ", "ob_lg_fz "), ("ob_solve(", "ob_lg_solve("),
               ("ob_eval<", "ob_lg_eval<"))
# ... and every caller of them in the photometry and the kernel bodies
_LG_CALLS = (("ob_cols(", "ob_cols_lg("), ("ob_cols_bd(", "ob_cols_bd_lg("))


def _lg_cols(ob):
    """ob_cols_lg and ob_cols_bd_lg from the oblate header's own text."""
    assert ob.count(_COLS_START) == 1
    cols = ob[ob.index(_COLS_START):]
    for old, new in _LG_RENAMES:
        assert old in cols, old
        cols = cols.replace(old, new)
    return cols


def _lg_calls(src):
    for old, new in _LG_CALLS:
        src = src.replace(old, new)
    return src


def _lg_fn():
    src = _OB_LG_FN
    for k, v in _OB_CONST.items():
        src = src.replace(k, v)
    return M._subst(src)


# ---------------------------------------------------------------------------
# the orbit: sky position (X, Y) and its derivatives (oblate_tau's frame)
# ---------------------------------------------------------------------------

_OB_ORBIT_FN = r"""
// circular: X = a sin phi, Y = -b cos phi; theta = (a, b)
inline void ob_xy_circ_d(float tau, float per, float av, float bv,
                         thread float *X, thread float *Y, thread bool *front,
                         thread float *dXp, thread float *dYp,
                         thread float *dXt, thread float *dYt) {
    float phi = MP_TWO_PI * tau / per;
    float s = metal::precise::sin(phi), c = metal::precise::cos(phi);
    *X = av * s;
    *Y = -(bv * c);
    *front = c > 0.0f;
    *dXp = av * c;
    *dYp = bv * s;
    dXt[0] = s;    dYt[0] = 0.0f;
    dXt[1] = 0.0f; dYt[1] = -c;
}
inline void ob_xy_circ(float tau, float per, float av, float bv,
                       thread float *X, thread float *Y, thread bool *front) {
    float a, b, ct[2], dt[2];
    ob_xy_circ_d(tau, per, av, bv, X, Y, front, &a, &b, ct, dt);
}
"""

_OB_ECC_FN = r"""
// the transit-anchored eccentric orbit: X = -u, Y = -v ci, the same solve
// as mp_z_ecc_d; theta = (a, ci, ecw, esw, es, ec, b1, a2, b2)
inline void ob_xy_ecc_d(float tau, float per, float av,
                        thread const float *o, thread float *X,
                        thread float *Y, thread bool *front,
                        thread float *dXp, thread float *dYp,
                        thread float *dXt, thread float *dYt,
                        bool all_slots) {
    float o_ecw = o[0], o_esw = o[1], o_es = o[2], o_ec = o[3];
    float o_b1 = o[4], o_a2 = o[5], o_b2 = o[6], o_e = o[7];
    float o_E0 = o[8], o_Mt = o[9], o_ci = o[10];
    float phi = MP_TWO_PI * tau / per;
SOLVE
    float uu = av * (-o_ecw * omcf - o_b1 * sind);
    float vv = av * (o_a2 * cosd - o_b2 * sind - o_esw);
    *X = -uu;
    *Y = -(vv * o_ci);
    *front = vv > 0.0f;
    float dud = av * (-o_ecw * sind - o_b1 * cosd);
    float dvd = av * (-o_a2 * sind - o_b2 * cosd);
    float Dk = 1.0f + o_es * sind - o_ec * cosd;   // d delta / d phi = 1 / Dk
    *dXp = -dud / Dk;
    *dYp = -(o_ci * dvd) / Dk;
    for (int k = 0; k < 9; ++k) { dXt[k] = 0.0f; dYt[k] = 0.0f; }
    dXt[0] = -uu / av;
    dYt[0] = -(vv * o_ci) / av;
    dYt[1] = -vv;
    // the seven eccentric-only slots are exactly zero on a circular chain
    // for (k, h), whose Jacobian vanishes at e = 0 -- but not for (e, w)
    // (d(e cos w)/de = cos w): the (e, w) kernels keep them (all_slots)
    if (all_slots || o_e != 0.0f) {
        dXt[2] = av * omcf;                          // ecw
        dYt[3] = av * o_ci;                          // esw
        dXt[4] = dud * omcf / Dk;                    // es (via delta)
        dYt[4] = o_ci * dvd * omcf / Dk;
        dXt[5] = -dud * sind / Dk;                   // ec (via delta)
        dYt[5] = -(o_ci * dvd * sind) / Dk;
        dXt[6] = av * sind;                          // b1
        dYt[7] = -(o_ci * av * cosd);                // a2
        dYt[8] = o_ci * av * sind;                   // b2
    }
}
inline void ob_xy_ecc(float tau, float per, float av, thread const float *o,
                      thread float *X, thread float *Y, thread bool *front) {
    float a, b, ct[9], dt[9];
    ob_xy_ecc_d(tau, per, av, o, X, Y, front, &a, &b, ct, dt, false);
}
"""

_OB_TRI_FN = r"""
// a tidally locked planet's outline at (s, c), the sin and cos of the angle
// along the orbit from conjunction, as oblate_tau.tidal_outline, with
// S / r2^2 = 1 + q T. The sky angle comes as its half-angle cos and sin, up
// to a common sign (the ellipse does not mind). ob_tri keeps what the chain
// below needs; ob_tw is the twist's sin^2, cos^2 and sin cos.
struct ob_tri { float m, t1, t2, T, sgn, hs, D, rho; };
struct ob_tw { float sig, chi, kap; };
inline ob_tw ob_twist(float tw) {
    float st = metal::precise::sin(tw), ct = metal::precise::cos(tw);
    ob_tw o;
    o.sig = st * st; o.chi = ct * ct; o.kap = st * ct;
    return o;
}
inline float ob_si(float ci) {
    return metal::precise::sqrt(max(1.0f - ci * ci, 1e-12f));
}
inline void ob_tri_frame(float s, float c, float ci, float si, float q,
                         float r2, ob_tw tw, thread ob_tri &t, thread float *r,
                         thread float *fl, thread float *cth, thread float *sth,
                         thread float *sqf) {
    float al = 6.0f + 9.0f * q, be = 2.0f - q, ci2 = ci * ci;
    float bs = be * tw.sig, bk = be * tw.kap;
    float Txx = al * s * s - bs * c * c;
    float Tyy = al * ci2 * c * c - bs * ci2 * s * s - be * tw.chi * si * si
                + 2.0f * bk * ci * si * s;
    t.m = 0.5f * (Txx + Tyy);
    t.t1 = 0.5f * (Txx - Tyy);
    t.t2 = bk * si * c - (al + bs) * ci * s * c;
    t.sgn = (q >= 0.0f) ? 1.0f : -1.0f;
    float T2 = t.t1 * t.t1 + t.t2 * t.t2;
    bool rnd = T2 < 1e-30f;              // a circular outline at any q
    t.T = metal::precise::sqrt(rnd ? 1e-30f : T2);
    t.D = t.sgn * q * t.T;
    t.hs = 1.0f + q * t.m;
    float Ah = metal::precise::sqrt(t.hs + t.D);
    float Bh = metal::precise::sqrt(t.hs - t.D);
    *fl = 2.0f * t.D / (Ah * (Ah + Bh));
    *sqf = metal::precise::sqrt(Bh / Ah);
    t.rho = metal::precise::sqrt(Ah * Bh);
    *r = r2 * t.rho;
    float c2 = rnd ? 1.0f : t.sgn * t.t1 / t.T;
    float s2 = rnd ? 0.0f : t.sgn * t.t2 / t.T;
    if (c2 >= 0.0f) {
        *cth = metal::precise::sqrt(0.5f * (1.0f + c2));
        *sth = 0.5f * s2 / *cth;
    } else {
        *sth = metal::precise::sqrt(0.5f * (1.0f - c2));
        *cth = 0.5f * s2 / *sth;
    }
}
// sky position and (s, c) on the circular orbit
inline void ob_xy_tri(float tau, float per, float av, float bv, thread float *X,
                      thread float *Y, thread bool *front, thread float *s,
                      thread float *c) {
    float phi = MP_TWO_PI * tau / per;
    *s = metal::precise::sin(phi);
    *c = metal::precise::cos(phi);
    *X = av * *s;
    *Y = -(bv * *c);
    *front = *c > 0.0f;
}
// the eccentric orbit evaluated at cos i = 1, where (X, Y) lies in the
// orbit's plane: (s, c), and the derivatives of nu and of ln rr
inline void ob_tri_geo(float X, float Y1, float dXp, float dYp,
                       thread const float *dXt, thread const float *dYt,
                       thread float *rr, thread float *s, thread float *c,
                       thread float *dnp, thread float *dnu, thread float *dlp,
                       thread float *dlr) {
    float rr2 = X * X + Y1 * Y1;
    *rr = metal::precise::sqrt(rr2);
    *s = X / *rr;
    *c = -Y1 / *rr;
    *dnp = (X * dYp - Y1 * dXp) / rr2;
    *dlp = (X * dXp + Y1 * dYp) / rr2;
    for (int k = 0; k < 9; ++k) {
        dnu[k] = (X * dYt[k] - Y1 * dXt[k]) / rr2;
        dlr[k] = (X * dXt[k] + Y1 * dYt[k]) / rr2;
    }
    dnu[0] = 0.0f;                        // a scales the orbit
    dnu[1] = 0.0f; dlr[1] = 0.0f;         // nor does the inclination enter
}
// the shape and the offset at separation rr (oblate_tau._tidal_instant):
// q (1 + 3 q)(1 - q) = Qr = tQ (a / rr)^3; gp is that cubic's slope; cm the
// offset's coefficient with a^-4 folded in
inline void ob_tri_sep(float rr, float av, float tQ, float rv, float cm,
                       thread float *q, thread float *r2, thread float *sc,
                       thread float *gp, thread float *Qr) {
    float x = av / rr;
    *Qr = tQ * x * x * x;
    float qq = *Qr / (1.0f + 2.0f * *Qr);
    for (int k = 0; k < 4; ++k)
        qq -= (qq * (1.0f + 3.0f * qq) * (1.0f - qq) - *Qr)
              / (1.0f + qq * (4.0f - 9.0f * qq));
    *q = qq;
    *gp = 1.0f + qq * (4.0f - 9.0f * qq);
    *r2 = rv * metal::precise::powr((1.0f + 3.0f * qq) * (1.0f - qq), -1.0f / 3.0f);
    float r22 = *r2 * *r2;
    *sc = 1.0f - cm * r22 * r22 * *r2 / rr;
}
// the scale and cos i onto (X, Y) and its tangents; (X1, Y1) keep the
// position the scale acts on
inline void ob_tri_scale(float ci, float sc, thread float *X, thread float *Y,
                         thread float *dXp, thread float *dYp, thread float *dXt,
                         thread float *dYt, thread float *X1, thread float *Y1) {
    *X1 = *X;
    *Y1 = *Y * ci;
    *X *= sc;
    *Y = *Y1 * sc;
    *dXp *= sc;
    *dYp *= ci * sc;
    for (int k = 0; k < 9; ++k) {
        dXt[k] *= sc;
        dYt[k] *= (k == 1) ? sc : ci * sc;
    }
    dXt[9] = 0.0f; dYt[9] = 0.0f;
}
// after ob_tri_chain: g[2] = d/dr2 and g[3] = d/dq at the node, into d/drv
// and d/dtQ, with d/d(ln rr), the explicit d/d(ln a), and d/dcm
inline void ob_tri_sep_chain(float q, float r2, float sc, float gp, float Qr,
                             float rv, float av, float rr, float cm_r2,
                             float X1, float Y1, thread float *g,
                             thread float *glr, thread float *gla,
                             thread float *gcm) {
    float P = g[0] * X1 + g[1] * Y1;      // d/d(the scale)
    float Dr = 1.0f - sc;
    float dlq = 1.0f / (3.0f * (1.0f - q)) - 1.0f / (1.0f + 3.0f * q);
    float Hq = g[3] + (g[2] * r2 - 5.0f * P * Dr) * dlq;
    float x = av / rr;
    *glr = -3.0f * Qr * Hq / gp + P * Dr;
    *gla = 3.0f * Qr * Hq / gp;
    *gcm = -P * cm_r2 / rr;
    g[3] = Hq * x * x * x / gp;
    g[2] = (g[2] * r2 - 5.0f * P * Dr) / rv;
}
// g = d/d(X, Y, r, f, theta) in, d/d(X, Y, r2, q, twist) out, with d/dnu and
// d/dci: through (hs, e1, e2) = (1 + q m, q t1, q t2) and T. The sky angle's
// term carries 1 / T, not 1 / D, and has no explicit d/dq: (e1, e2) turns
// with (t1, t2), so nothing diverges at the sphere.
inline void ob_tri_chain(thread const ob_tri &t, float s, float c, float ci,
                         float si, float q, ob_tw tw, float r, float fl,
                         thread float *g, thread float *gnu, thread float *gci) {
    float al = 6.0f + 9.0f * q, be = 2.0f - q, ci2 = ci * ci;
    float gr = g[2] * r;
    float E = t.hs * t.hs - t.D * t.D;
    float Qd = (t.hs + t.D) * (t.hs + t.D) * (1.0f - fl);
    float Gs = 0.5f * gr * t.hs / E - g[3] * t.D / Qd;
    float GD = -0.5f * gr * t.D / E + g[3] * t.hs / Qd;
    float c2 = t.sgn * t.t1 / t.T, s2 = t.sgn * t.t2 / t.T;
    float gT = 0.5f * t.sgn * g[4] / t.T;
    float qG1 = q * GD * c2 - gT * s2, gxy = q * GD * s2 + gT * c2;
    float qGs = q * Gs;
    float gxx = 0.5f * (qGs + qG1), gyy = 0.5f * (qGs - qG1);
    float sc = s * c, cc = c * c, ss = s * s;
    float sig = tw.sig, chi = tw.chi, kap = tw.kap;
    float ab = al + be * sig, bk = be * kap, dk = chi - sig;
    *gnu = 2.0f * gxx * ab * sc - gxy * (ab * ci * (cc - ss) + bk * si * s)
           + 2.0f * gyy * ci * (bk * si * c - ci * ab * sc);
    *gci = -gxy * (ab * sc + bk * c * ci / si)
           + 2.0f * gyy * (ci * (al * cc - be * sig * ss + be * chi)
                           + bk * s * (si - ci2 / si));
    float gtw = -2.0f * gxx * bk * cc
                + gxy * (be * dk * si * c - 2.0f * bk * ci * sc)
                + 2.0f * gyy * (bk * (si * si - ci2 * ss) + be * dk * ci * si * s);
    g[3] = Gs * t.m + GD * t.sgn * t.T
           + gxx * (9.0f * ss + sig * cc)
           - gxy * ((9.0f - sig) * ci * sc + kap * si * c)
           + gyy * (9.0f * ci2 * cc + sig * ci2 * ss + chi * si * si
                    - 2.0f * kap * ci * si * s);
    g[2] *= t.rho;
    g[4] = gtw;
}
"""

_OB_PHOT_FN = r"""
// F - 1 = (E0 - sum w_j T_j) * inv_norm
inline float ob_phot(float X, float Y, float r, float fl, float cth, float sth,
                     float sqf, thread const float *wv, float inv_norm) {
    float Bc[HYB_NCOL];
    ob_cols(X, Y, r, fl, cth, sth, sqf, Bc);
    float num = Bc[0];
    for (int j = 0; j < HYB_NW; ++j) num -= wv[j] * Bc[j + 1];
    return num * inv_norm;
}
// F and its gradient g = d/d(X, Y, r, f, theta), dFdw
inline float ob_phot_d(float X, float Y, float r, float fl, float cth,
                       float sth, float sqf, thread const float *wv,
                       float inv_norm, thread float *g, thread float *dFdw) {
    float wct[HYB_NCOL], Bc[HYB_NCOL];
    wct[0] = inv_norm;
    for (int j = 0; j < HYB_NW; ++j) wct[j + 1] = -wv[j] * inv_norm;
    ob_cols_bd(X, Y, r, fl, cth, sth, sqf, wct, Bc, g);
    float num = Bc[0];
    for (int j = 0; j < HYB_NW; ++j) num -= wv[j] * Bc[j + 1];
    float F = num * inv_norm;
    for (int j = 0; j < HYB_NW; ++j)
        dFdw[j] = (-Bc[j + 1] + F * HYB_NORM[j + 1]) * inv_norm;
    return F;
}
"""

_OB_ORBITS = {
    "circ": dict(
        inputs=["bin"], load="    float bv  = bin[y];\n",
        xy="ob_xy_circ(TT, per, av, bv, &X, &Y, &front);",
        xyd="ob_xy_circ_d(TT, per, av, bv, &X, &Y, &front, &dXp, &dYp, dXt, dYt);",
        nth=2, live="2"),
    "ecc": dict(
        inputs=["orb"],
        load="    float o[NORB_I];\n"
             "    for (int c = 0; c < NORB_I; ++c) "
             "o[c] = orb[y * NORB_C + (uint)c];\n",
        xy="ob_xy_ecc(TT, per, av, o, &X, &Y, &front);",
        xyd="ob_xy_ecc_d(TT, per, av, o, &X, &Y, &front, &dXp, &dYp, dXt, dYt, false);",
        nth=9, live="((o[7] != 0.0f) ? 9 : 2)"),
}
# the (e, w) route (TransitModel with an array ecc): every slot live, so
# d/de is exact at e = 0 (see ob_xy_ecc_d)
_OB_ORBITS["eccew"] = dict(
    _OB_ORBITS["ecc"],
    xyd="ob_xy_ecc_d(TT, per, av, o, &X, &Y, &front, &dXp, &dYp, dXt, dYt, true);",
    live="9")
# a tidally locked planet: r, f and theta hold (r2, q, the twist), and each
# node writes its own outline over the head's r, fl, cth, sth, sqf
_TRI_SET = ("ob_tri_frame(ts, tc, ci, si, tq, r2, tw, tf, &r, &fl, &cth, &sth, "
            "&sqf);")
# A node whose centre is further from the star's than 1 + the ellipsoid's
# longest axis adds exactly nothing: it leaves before any outline work (lim2
# is that distance squared, with rounding room; a NaN keeps the node).
_TRI_OFF = "if (front && X * X + Y * Y >= lim2) front = false; "
_TRI_LOAD = ("    float r2 = rin[y], tq = fin[y];\n"
             "    float si = ob_si(ci);\n"
             "    ob_tw tw = ob_twist(thin[y]);\n"
             "    ob_tri tf;\n"
             "    float ts, tc;\n"
             "    float lim2 = 1.0f + 1.001f * fabs(r2) * max(1.0f + 3.0f * tq, 1.0f - tq);\n"
             "    lim2 *= lim2;\n")
_OB_ORBITS["tri"] = dict(
    inputs=["bin"],
    load="    float bv  = bin[y];\n    float ci  = bv / av;\n" + _TRI_LOAD,
    xy="ob_xy_tri(TT, per, av, bv, &X, &Y, &front, &ts, &tc); " + _TRI_OFF
       + "if (front) { " + _TRI_SET + " }",
    xyd="ob_xy_circ_d(TT, per, av, bv, &X, &Y, &front, &dXp, &dYp, dXt, dYt); "
        + _TRI_OFF + "if (front) { ts = dXt[0]; tc = -dYt[1]; " + _TRI_SET + " }",
    nth=2, live="2", tidal=True,
    dphi="g_nu",
    th="            a_th[0] -= w * g_ci * ci / av;\n"
       "            a_th[1] += w * g_ci / av;\n")
# an eccentric chain's r, f and theta hold (rv, the cubic's Q, the twist), its
# packed orbit one more column, the offset's coefficient over a^4, and each
# node solves q and r2 at its own separation (ob_tri_sep)
_TRI_STRIDE = f"{M.NORB + 1}u"
_TRI_ECC_LOAD = ("    float o[NORB_I];\n"
                 f"    for (int c = 0; c < NORB_I; ++c) o[c] = orb[y * {_TRI_STRIDE} + (uint)c];\n"
                 f"    float cm = orb[y * {_TRI_STRIDE} + NORB_C];\n"
                 "    float ci = o[10];\n"
                 "    o[10] = 1.0f;\n"
                 "    float rv = rin[y], tQ = fin[y];\n"
                 "    float si = ob_si(ci);\n"
                 "    ob_tw tw = ob_twist(thin[y]);\n"
                 "    ob_tri tf;\n"
                 "    float ts, tc, tq, r2, sc, gp, Qr, rr, X1, Y1;\n"
                 "    float dnp, dlp, dnu[9], dlr[9];\n"
                 "    float lim2 = 1.0f + TRI_LONG * fabs(rv);\n"
                 "    lim2 *= lim2 / TRI_SC2;\n")
# the same exit before the node's solve, on the position at cos i with no
# offset: inside the domain (oblate_tau._tidal_domain) the longest axis is
# under TRI_LONG rv and the offset's scale above sqrt(TRI_SC2); outside it
# the chain is NaN
_TRI_ECC_OFF = "if (front && X * X + Y * Y * ci * ci >= lim2) front = false; "
_TRI_ECC_XY = ("ob_xy_ecc(TT, per, av, o, &X, &Y, &front); " + _TRI_ECC_OFF
               + "if (front) { "
               "rr = metal::precise::sqrt(X * X + Y * Y); ts = X / rr; tc = -Y / rr; "
               "ob_tri_sep(rr, av, tQ, rv, cm, &tq, &r2, &sc, &gp, &Qr); "
               "X *= sc; Y *= ci * sc; " + _TRI_SET + " }")


def _tri_ecc(all_slots):
    return dict(
        inputs=["orb"], load=_TRI_ECC_LOAD, xy=_TRI_ECC_XY,
        xyd=f"ob_xy_ecc_d(TT, per, av, o, &X, &Y, &front, &dXp, &dYp, dXt, dYt, "
            f"{all_slots}); " + _TRI_ECC_OFF + "if (front) { "
            "ob_tri_geo(X, Y, dXp, dYp, dXt, dYt, &rr, &ts, &tc, "
            "&dnp, dnu, &dlp, dlr); "
            "ob_tri_sep(rr, av, tQ, rv, cm, &tq, &r2, &sc, &gp, &Qr); "
            "ob_tri_scale(ci, sc, &X, &Y, &dXp, &dYp, dXt, dYt, &X1, &Y1); "
            + _TRI_SET + " }",
        nth=10, tidal=True, live="10", dphi="g_nu * dnp + g_lr * dlp",
        post="            float g_lr, g_la, g_cm;\n"
             "            { float r22 = r2 * r2;\n"
             "              ob_tri_sep_chain(tq, r2, sc, gp, Qr, rv, av, rr, r22 * r22 * r2,\n"
             "                               X1, Y1, g, &g_lr, &g_la, &g_cm); }\n",
        th="            for (int k = 0; k < 9; ++k) a_th[k] += w * (g_nu * dnu[k] + g_lr * dlr[k]);\n"
           "            a_th[0] += w * g_la / av;\n"
           "            a_th[1] += w * g_ci;\n"
           "            a_th[9] += w * g_cm;\n")


_OB_ORBITS["triecc"] = _tri_ecc("false")
_OB_ORBITS["trieccew"] = _tri_ecc("true")

_OB_HEAD = """
    uint x = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    if (x >= (uint)npts) return;
    uint i = y * (uint)npts + x;

    float tau0 = taui[i];
    float per = perin[y];
    float av  = ain[y];
ORB_LOAD
    float r   = rin[y];
    float fl  = fin[y];
    float th  = thin[y];
    float cth = metal::precise::cos(th), sth = metal::precise::sin(th);
    float sqf = metal::precise::sqrt(1.0f - fl);
    float hw_exp = 0.5f * expt;
"""

_W_LOADS = """    float wv[HYB_NW];
    float inv_norm = MP_PI;
    for (int q = 0; q < HYB_NW; ++q) {
        wv[q] = win[y * (uint)HYB_NW + (uint)q];
        inv_norm -= wv[q] * HYB_NORM[q + 1];
    }
    inv_norm = 1.0f / inv_norm;
"""

# forward: F (scalar) or the NCOL basis columns, by one exposure rule
_OB_FWD = _OB_HEAD + "W_LOADS" + """
    float X, Y;
    bool front;
    float acc[NACC];
    for (int q = 0; q < NACC; ++q) acc[q] = 0.0f;
    float val[NACC];
    float S = 0.0f;
    int n_node = (mode == MODE_NONE) ? 1 : ((mode == MODE_SUPER) ? nsub : 5 * ngl);
""" + M._TAU_EDGES + """
    for (int node = 0; node < n_node; ++node) {
        float tt, w;
        if (mode == MODE_NONE) {
            tt = tau0; w = 1.0f;
        } else if (mode == MODE_SUPER) {
            float frac = (nsub == 1) ? 0.5f : (float)node / (float)(nsub - 1);
            tt = (tau0 - hw_exp) + 2.0f * hw_exp * frac; w = 1.0f;
        } else {
            int iv = node / ngl, j = node - iv * ngl;
            float lo = edge[iv], hi = edge[iv + 1];
            float hw = 0.5f * (hi - lo);
            tt = 0.5f * (lo + hi) + hw * xg[j];
            w = hw * wg[j];
        }
        // a node of zero weight (an empty sub-interval of the contact
        // split) adds exactly nothing: skip its evaluation
        front = false;
        if (w != 0.0f) { ORB_XY(tt) }
        if (front) {
            EVAL
            for (int q = 0; q < NACC; ++q) acc[q] += w * val[q];
        }
        S += w;
    }
    float inv = (S > 0.0f) ? (1.0f / S) : 0.0f;
    for (int q = 0; q < NACC; ++q) out[(uint)NACC * i + (uint)q] = acc[q] * inv;
"""

_EVAL_F = "val[0] = ob_phot(X, Y, r, fl, cth, sth, sqf, wv, inv_norm);"
_EVAL_B = "ob_cols(X, Y, r, fl, cth, sth, sqf, val);"

# Backward. Per-point gradient in tau; per-chain gradients in gpar slots
# (per, theta..., r, f, theta_sky, then the weights), reduced by simd_sum
# over the active lanes as the generic tau VJP does. The quadrature's exact
# tau derivative (the Leibniz edge terms and the A/S quotient) is the
# generic body's, written here for the (X, Y) chain.
_OB_VJP = _OB_HEAD + "W_LOADS" + "CT_LOAD" + """
    float X, Y, dXp, dYp;
    float dXt[NTH], dYt[NTH];
    bool front;
    float g[5];
    float dFdw[NWS];
    float A = 0.0f, S = 0.0f, dA = 0.0f, dS = 0.0f;
    float a_per = 0.0f, a_r = 0.0f, a_f = 0.0f, a_ts = 0.0f;
    float a_th[NTH], a_w[NWS];
    for (int k = 0; k < NTH; ++k) a_th[k] = 0.0f;
    for (int q = 0; q < NWS; ++q) a_w[q] = 0.0f;
    int n_node = (mode == MODE_NONE) ? 1 : ((mode == MODE_SUPER) ? nsub : 5 * ngl);
""" + M._TAU_EDGES + """
    for (int node = 0; node < n_node; ++node) {
        float tt, w, dtt, dw;
        if (mode == MODE_NONE) {
            tt = tau0; w = 1.0f; dtt = 1.0f; dw = 0.0f;
        } else if (mode == MODE_SUPER) {
            float frac = (nsub == 1) ? 0.5f : (float)node / (float)(nsub - 1);
            tt = (tau0 - hw_exp) + 2.0f * hw_exp * frac;
            w = 1.0f; dtt = 1.0f; dw = 0.0f;
        } else {
            int iv = node / ngl, j = node - iv * ngl;
            float lo = edge[iv], hi = edge[iv + 1];
            float dlo = dedge[iv], dhi = dedge[iv + 1];
            float hw = 0.5f * (hi - lo), dhw = 0.5f * (dhi - dlo);
            tt = 0.5f * (lo + hi) + hw * xg[j];
            dtt = 0.5f * (dlo + dhi) + dhw * xg[j];
            w = hw * wg[j];
            dw = dhw * wg[j];
        }
        front = false;
        if (w != 0.0f || dw != 0.0f) { ORB_XYD(tt) }
        float f = 0.0f, dfdtt = 0.0f;
        if (front) {
            EVAL_D
            // parameter partials integrate with the SAME rule (the contacts'
            // own dependence is not chased: interior split points)
            float dFdphi = g[0] * dXp + g[1] * dYp;
            dfdtt = dFdphi * (MP_TWO_PI / per);
            a_per += w * (-dfdtt * tt / per);
            for (int k = 0; k < NTH; ++k) a_th[k] += w * (g[0] * dXt[k] + g[1] * dYt[k]);
            a_r  += w * g[2];
            a_f  += w * g[3];
            a_ts += w * g[4];
            for (int q = 0; q < NWS; ++q) a_w[q] += w * dFdw[q];
        }
        A += w * f;   S += w;
        dA += dw * f + w * dfdtt * dtt;
        dS += dw;
    }
    float g_tau = 0.0f;
    float p_per = 0.0f, p_r = 0.0f, p_f = 0.0f, p_ts = 0.0f;
    float p_th[NTH], p_w[NWS];
    for (int k = 0; k < NTH; ++k) p_th[k] = 0.0f;
    for (int q = 0; q < NWS; ++q) p_w[q] = 0.0f;
    if (S > 0.0f) {
        float inv = 1.0f / S;
        g_tau = ctv * (dA * S - A * dS) * inv * inv;
        p_per = ctv * a_per * inv;
        for (int k = 0; k < NTH; ++k) p_th[k] = ctv * a_th[k] * inv;
        p_r  = ctv * a_r * inv;
        p_f  = ctv * a_f * inv;
        p_ts = ctv * a_ts * inv;
        for (int q = 0; q < NWS; ++q) p_w[q] = ctv * a_w[q] * inv;
    }
    gtau[i] = g_tau;
    int n_live = TH_LIVE;                     // uniform over the simdgroup
    p_per = metal::simd_sum(p_per);
    for (int k = 0; k < NTH; ++k)
        if (k < n_live) p_th[k] = metal::simd_sum(p_th[k]);
    p_r  = metal::simd_sum(p_r);
    p_f  = metal::simd_sum(p_f);
    p_ts = metal::simd_sum(p_ts);
    for (int q = 0; q < NWS; ++q) p_w[q] = metal::simd_sum(p_w[q]);
    if (metal::simd_is_first()) {
        uint ngrp = ((uint)npts + 31u) / 32u;
        uint ob = y * NSLOT_C * ngrp + x / 32u;
        gpar[ob] = p_per;
        for (int k = 0; k < NTH; ++k)
            if (k < n_live) gpar[ob + (1u + (uint)k) * ngrp] = p_th[k];
        gpar[ob + (1u + NTH_U) * ngrp] = p_r;
        gpar[ob + (2u + NTH_U) * ngrp] = p_f;
        gpar[ob + (3u + NTH_U) * ngrp] = p_ts;
        for (int q = 0; q < NWS; ++q)
            gpar[ob + (4u + NTH_U + (uint)q) * ngrp] = p_w[q];
    }
"""

# scalar: F with the law's weights; basis: the cotangent contracted into
# the columns, ctv = 1 (as metal._tau_vjp_b_g) and no weight slots
_EVAL_D = "f = ob_phot_d(X, Y, r, fl, cth, sth, sqf, wv, inv_norm, g, dFdw);"
_EVAL_BD = ("{ float Bc[HYB_NCOL];\n"
            "              ob_cols_bd(X, Y, r, fl, cth, sth, sqf, wct, Bc, g);\n"
            "              f = 0.0f;\n"
            "              for (int q = 0; q < HYB_NCOL; ++q) f += wct[q] * Bc[q]; }")
_CT_SCALAR = "    float ctv = ct[i];\n"
_CT_BASIS = ("    float wct[HYB_NCOL];\n"
             "    for (int q = 0; q < HYB_NCOL; ++q)\n"
             "        wct[q] = ct[(uint)HYB_NCOL * i + (uint)q];\n"
             "    float ctv = 1.0f;\n")


# the VJP body's two chain points, for the tidal plug-ins only
_TRI_PHI = "            float dFdphi = g[0] * dXp + g[1] * dYp;\n"
_TRI_TH = ("            for (int k = 0; k < NTH; ++k) a_th[k] += w * "
           "(g[0] * dXt[k] + g[1] * dYt[k]);\n")


# The contact rule for an outline beyond the two-crossing domain splits each
# exposure at every one of its kinks inside it (oblate_tau._large_kinks, as
# tau offsets; +inf in unused slots), up to all NKINK of them, as the graph's
# _exposure_nodes_kinks with _split_count's split. The pieces after the
# last kink are empty, and a node of zero weight is never evaluated.
_LG_EDGES = """
    float t1 = tau0 - hw_exp, t2 = tau0 + hw_exp;
    float edge[NKINK + 2]; float dedge[NKINK + 2];
    edge[0] = t1;  dedge[0] = 1.0f;
    edge[NKINK + 1] = t2;  dedge[NKINK + 1] = 1.0f;
    {
        int ne = 0;
        for (int c = 0; c < NKINK; ++c) {
            float kt = cs[y * NKINK_U + (uint)c];
            if (kt > t1 && kt < t2) { edge[1 + ne] = kt; dedge[1 + ne] = 0.0f; ++ne; }
        }
        for (int c = ne; c < NKINK; ++c) { edge[1 + c] = t2; dedge[1 + c] = 1.0f; }
    }
"""


# The contact eclipse's skip (metal._TAU_SKIP) for an outline beyond the
# two-crossing domain, whose cs row holds its kinks: the first is the first
# contact, and the last finite one the last -- unless every slot is filled,
# when kinks may lie beyond them and no exposure after them is skipped.
_LG_SKIP = """
    float sc0 = cs[y * NKINK_U], sc3 = sc0;
    for (int c = 1; c < NKINK; ++c) {
        float kt = cs[y * NKINK_U + (uint)c];
        if (metal::isfinite(kt)) sc3 = kt;
    }
    bool sfull = metal::isfinite(cs[y * NKINK_U + (uint)(NKINK - 1)]);
    float smg = 1e-3f * (sc3 - sc0) + 2e-6f * per;
    bool skip = metal::isfinite(sc0) && sc3 > sc0
                && (tau0 + hw_exp < sc0 - smg
                    || (!sfull && tau0 - hw_exp > sc3 + smg));
"""


def _tri_vjp(body, plug):
    assert body.count(_TRI_PHI) == 1 and body.count(_TRI_TH) == 1
    chain = ("            float g_nu, g_ci;\n"
             "            ob_tri_chain(tf, ts, tc, ci, si, tq, tw, r, fl, g, "
             "&g_nu, &g_ci);\n" + plug.get("post", ""))
    return (body.replace(_TRI_PHI, chain + _TRI_PHI.replace(
                ";\n", f" + {plug['dphi']};\n"))
                .replace(_TRI_TH, _TRI_TH + plug["th"]))


def _nslot(law, orbit, basis):
    """gpar slots: per, theta..., r, f, theta_sky, then n_w weights."""
    return 4 + _OB_ORBITS[orbit]["nth"] + (0 if basis else get_law(law).n_w)


def _src(body: str, orbit: str, law, basis: bool, vjp: bool,
         large: bool = False) -> str:
    import re
    plug = _OB_ORBITS[orbit]
    if large:
        from .oblate_tau import _N_EVENTS
        assert body.count(M._TAU_EDGES) == 1
        assert body.count("nsub : 5 * ngl);") == 1
        body = body.replace(M._TAU_EDGES, _LG_EDGES.replace(
            "NKINK_U", f"{_N_EVENTS}u").replace("NKINK", str(_N_EVENTS)))
        # a piece per kink, up to all of them (_LG_EDGES)
        body = body.replace("nsub : 5 * ngl);", f"nsub : {_N_EVENTS + 1} * ngl);")
    nth = plug["nth"]
    nw = 0 if basis else get_law(law).n_w
    if plug.get("tidal") and vjp:
        body = _tri_vjp(body, plug)
    s = (body.replace("ORB_LOAD\n", plug["load"])
             .replace("W_LOADS", "" if basis else _W_LOADS)
             .replace("CT_LOAD", _CT_BASIS if basis else _CT_SCALAR))
    s = re.sub(r"ORB_XYD\((\w+)\)", lambda m: plug["xyd"].replace("TT", m.group(1)), s)
    s = re.sub(r"ORB_XY\((\w+)\)", lambda m: plug["xy"].replace("TT", m.group(1)), s)
    if vjp:
        s = s.replace("EVAL_D", _EVAL_BD if basis else _EVAL_D)
        # a zero-length weight array is not C++: keep one dead slot
        s = s.replace("NWS", str(max(nw, 1)))
        if basis:
            s = (s.replace("for (int q = 0; q < 1; ++q) a_w[q] += w * dFdw[q];", "")
                  .replace("    for (int q = 0; q < 1; ++q)\n"
                           "            gpar[ob + (4u + NTH_U + (uint)q) * ngrp] = p_w[q];\n", ""))
    else:
        s = s.replace("EVAL", _EVAL_B if basis else _EVAL_F)
        s = s.replace("NACC", "HYB_NCOL" if basis else "1")
    if plug.get("tidal"):
        from .oblate_tau import _TIDAL_LONG_MAX, _TIDAL_OFFSET_MAX
        s = (s.replace("TRI_LONG", f"{1.001 * _TIDAL_LONG_MAX:.6f}f")
              .replace("TRI_SC2", f"{(0.99 - _TIDAL_OFFSET_MAX) ** 2:.6f}f"))
    s = (s.replace("TH_LIVE", plug["live"])
          .replace("NSLOT_C", f"{_nslot(law, orbit, basis)}u")
          .replace("NTH_U", f"{nth}u")
          .replace("NTH", str(nth))
          .replace("NORB_I", str(M.NORB))
          .replace("NORB_C", f"{M.NORB}u"))
    for marker in ("ORB_", "TH_LIVE", "NTH", "NSLOT", "EVAL", "NACC", "NWS",
                   "W_LOADS", "CT_LOAD", "TRI_"):
        assert marker not in s, f"unexpanded {marker} in oblate tau kernel"
    if large:
        s = _lg_calls(s)
    return M._tau_src(s)


def _header(law, orbit, large=False):
    hdr = M._HEADER + M._phot_header()
    if orbit in ("ecc", "eccew", "triecc", "trieccew"):
        hdr += M._ecc_header()
        hdr += M._subst(_OB_ECC_FN.replace("SOLVE", M._SOLVE))
    hdr += M._subst(_OB_ORBIT_FN)
    ob = _ob_header(law, large)
    if orbit.startswith("tri"):
        hdr += M._subst(_OB_TRI_FN)
        # d/dtheta below f_sw (_TRI_SPH_RETURN)
        assert ob.count(_SPH_RETURN) == 1 and ob.count(_G4_LINE) == 1
        ob = (ob.replace(_SPH_RETURN, _TRI_SPH_RETURN)
                .replace(_G4_LINE, _TRI_G4_LINE))
    if large:
        return hdr + ob + _lg_fn() + _lg_cols(ob) + _lg_calls(M._subst(_OB_PHOT_FN))
    return hdr + ob + M._subst(_OB_PHOT_FN)


def _get_kernels(law, orbit: str, basis: bool, large: bool = False):
    """``large``: the general form beyond the two-crossing domain, with the
    contact rule split at the kinks (_LG_EDGES); without it the sources are
    exactly what they were."""
    law = get_law(law)
    key = ("obl", law.definition, orbit, basis) + (("large",) if large else ())
    if key not in M._kernels:
        hdr = _header(law, orbit, large)
        ins = (["taui", "perin", "ain"] + _OB_ORBITS[orbit]["inputs"]
               + ["rin", "fin", "thin"] + ([] if basis else ["win"])
               + ["cs", "xg", "wg", "expt", "mode", "ngl", "nsub", "npts"])
        tag = (f"{_law_tag(law)}_{orbit}{'_b' if basis else ''}"
               f"{'_large' if large else ''}")
        M._kernels[key] = (
            mx.fast.metal_kernel(
                name=f"mp_otau_fwd_{tag}", input_names=ins,
                output_names=["out"], header=hdr,
                source=_src(_OB_FWD, orbit, law, basis, False, large)),
            mx.fast.metal_kernel(
                name=f"mp_otau_vjp_{tag}", input_names=ins[:-1] + ["ct", "npts"],
                output_names=["gtau", "gpar"], header=hdr,
                source=_src(_OB_VJP, orbit, law, basis, True, large)))
    return M._kernels[key]


def _make_core(law, exp_time, mode, n_gl, n_sub, orbit, basis, large=False):
    """custom_function over the oblate tau kernels. Primals:
    (tau2d, period, a, shape, r, f, theta, [w2d,] cs) -- metal_hybrid's,
    with the per-chain flattening and sky angle after r; with ``large``,
    cs holds the kinks."""
    law = get_law(law)
    key = ("obl", law.definition, orbit, bool(basis), float(exp_time),
           int(mode), int(n_gl), int(n_sub)) + (("large",) if large else ())
    if key in M._tau_cores:
        return M._tau_cores[key]
    from .exposure import gauss_legendre
    xg_np, wg_np = gauss_legendre(n_gl)
    nth = _OB_ORBITS[orbit]["nth"]
    nslot = _nslot(law, orbit, basis)
    ncol = law.n_col

    def _static(dtype):
        return mx.array(xg_np, dtype=dtype), mx.array(wg_np, dtype=dtype)

    def _fwd(*primals):
        tau2d = primals[0]
        n, m = tau2d.shape
        xg, wg = _static(tau2d.dtype)
        k = _get_kernels(law, orbit, basis, large)[0]
        out = k(inputs=[*primals, xg, wg, exp_time, mode, n_gl, n_sub, int(m)],
                output_shapes=[(n, m, ncol) if basis else (n, m)],
                output_dtypes=[mx.float32],
                grid=(m, n, 1), threadgroup=(256, 1, 1))[0]
        return out

    def _vjp(primals, cotangent, output):
        ct = cotangent if isinstance(cotangent, mx.array) else cotangent[0]
        tau2d = primals[0]
        n, m = tau2d.shape
        cols = (m + 31) // 32
        xg, wg = _static(tau2d.dtype)
        k = _get_kernels(law, orbit, basis, large)[1]
        gtau, gpar = k(
            inputs=[*primals, xg, wg, exp_time, mode, n_gl, n_sub, ct, int(m)],
            output_shapes=[(n, m), (n, nslot, cols)],
            output_dtypes=[mx.float32] * 2, init_value=0.0,
            grid=(m, n, 1), threadgroup=(256, 1, 1))
        g = mx.sum(gpar, axis=2)
        g_per, g_a = g[:, 0], g[:, 1]
        if orbit in ("circ", "tri"):
            g_shape = g[:, 2]
        else:
            tri = orbit.startswith("tri")
            g_shape = mx.zeros((n, M.NORB + int(tri)), dtype=g.dtype)
            cols = M._ECC_TH_COLS + ([M.NORB] if tri else [])
            g_shape[:, mx.array(cols)] = g[:, 2:1 + nth]
        g_r, g_f, g_th = g[:, 1 + nth], g[:, 2 + nth], g[:, 3 + nth]
        ws = () if basis else (g[:, 4 + nth:4 + nth + law.n_w],)
        return (gtau, g_per, g_a, g_shape, g_r, g_f, g_th, *ws,
                mx.zeros_like(primals[-1]))

    if basis:
        @mx.custom_function
        def core(tau2d, period, a, shape, r, f, theta, cs):
            return _fwd(tau2d, period, a, shape, r, f, theta, cs)
    else:
        @mx.custom_function
        def core(tau2d, period, a, shape, r, f, theta, w2d, cs):
            return _fwd(tau2d, period, a, shape, r, f, theta, w2d, cs)
    core.vjp(_vjp)
    M._tau_cores[key] = core
    return core


def flux_dev_from_tau_oblate_kernel(tau2d, per_c, a_c, b_c, r_c, f_c, th_c,
                                    w2d, exp_time, mode, n_gl, n_sub, law,
                                    basis=False, k=None, h=None, ew=False,
                                    tidal=False, cm=None, large=False):
    """The fp32 kernel route of ``oblate_tau.flux_dev_from_tau_oblate``:
    canonical (n,) parameters in, (n, m) or (n, m, ncol) out. Contacts are
    the oblate per-side ones (detached), as tau offsets, solved only for
    the contact rule (the other rules never read them). ``ew``: (k, h)
    hold (e, w) (oblate_tau._orbit_consts). ``tidal``: (r_c, f_c, th_c)
    hold (rv, q, tw), cm the offset's coefficient; a circular chain's
    (a_c, b_c) hold the offset already. ``large``: the outline may leave
    the two-crossing domain -- the kernels' general form, and the contact
    rule split at its kinks (large_kinks_kernel) rather than four
    contacts."""
    from .oblate_tau import _contact_kh, _orbit_consts, _tidal_g, _tidal_r2
    n = tau2d.shape[0]
    ecc = k is not None
    contact = mode == M._INT_CONTACT and exp_time > 0.0
    solve = large_kinks_kernel if large else contact_offsets_oblate_kernel
    if tidal and not ecc:
        # the slot takes r2: the map from rv is ordinary autodiff
        r_c = _tidal_r2(r_c, f_c)
    q_c = f_c
    if ecc:
        from .anchored import pack_orbit_constants
        ci, consts = _orbit_consts(a_c, b_c, k, h, ew)
        shape = pack_orbit_constants(None, None, ci, consts=consts)
        if tidal:
            shape = mx.concatenate([shape, (cm / a_c ** 4)[:, None]], axis=1)
            f_c = _tidal_g(q_c)
        if contact:
            kc, hc = _contact_kh(k, h, ew)
            cs = solve(a_c, b_c, r_c, q_c, th_c, kc, hc, ci, consts=consts,
                       tidal=tidal, cm=cm)
    else:
        shape = b_c
        if contact:
            cs = solve(a_c, b_c, r_c, f_c, th_c, tidal=tidal)
    if contact:
        cs = mx.stop_gradient(cs * (per_c / (2.0 * math.pi))[:, None])
    else:
        from .oblate_tau import _N_EVENTS
        cs = mx.zeros((n, _N_EVENTS if large else 4), dtype=tau2d.dtype)
    orbit = "circ" if not ecc else ("eccew" if ew else "ecc")
    orbit = {"circ": "tri", "ecc": "triecc", "eccew": "trieccew"}[orbit] if tidal else orbit
    core = _make_core(law, exp_time, mode, n_gl, n_sub, orbit, basis, large)
    ws = () if basis else (w2d,)
    return core(tau2d, per_c, a_c, shape, r_c, f_c, th_c, *ws, cs)


# ---------------------------------------------------------------------------
# kinks of an outline beyond the two-crossing domain: one thread per chain
# ---------------------------------------------------------------------------
#
# oblate_tau._large_kinks in one launch, as metal_rings' kinks for a ring:
# the outline's limb-crossing count sampled across the window in which its
# circumscribed circle can touch the star, every change bisected. The
# orbits are the contact kernel's (a locked planet's outline at each phase).

_OB_LG_KINK_FN = r"""
// float-float arithmetic (error-free sums; products by fma)
inline float2 ob_ff_sum(float a, float b) {
    float s = a + b, bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}
inline float2 ob_ff_prod(float a, float b) {
    float p = a * b;
    return float2(p, fma(a, b, -p));
}
inline float2 ob_ff_add(float2 x, float2 y) {
    float2 s = ob_ff_sum(x.x, y.x);
    return ob_ff_sum(s.x, s.y + (x.y + y.y));
}
inline float2 ob_ff_mul(float2 x, float2 y) {
    float2 p = ob_ff_prod(x.x, y.x);
    return ob_ff_sum(p.x, p.y + (x.x * y.y + x.y * y.x));
}
inline float2 ob_ff_sc(float2 x, float k) {
    float2 p = ob_ff_prod(x.x, k);
    return ob_ff_sum(p.x, p.y + x.y * k);
}

// oblate_tau._crossings: the outline's limb crossings in closed form, and
// the limb quartic's discriminant
inline int ob_lg_cross(float x0, float y0, float A, float B, thread float *Dout) {
    float c0 = x0 * x0 + y0 * y0 + 0.5f * (A * A + B * B) - 1.0f;
    float al = A * x0, S2 = 0.25f * (A * A - B * B);
    float qa = c0 - 2.0f * al + 2.0f * S2, qe = c0 + 2.0f * al + 2.0f * S2;
    float qb = 4.0f * (B * y0), qc = 2.0f * c0 - 12.0f * S2;
    float2 A_ = float2(qa, 0.0f), C_ = float2(qc, 0.0f), E_ = float2(qe, 0.0f);
    float2 s = ob_ff_sum(qa, qe), p = ob_ff_prod(qa, qe);
    float2 Bq = ob_ff_prod(qb, qb), c2 = ob_ff_prod(qc, qc);
    float2 cs = ob_ff_mul(C_, s), cp = ob_ff_mul(C_, p);
    float2 K1 = ob_ff_add(ob_ff_add(ob_ff_sc(ob_ff_mul(p, p), -192.0f),
                                    ob_ff_sc(ob_ff_mul(cp, s), 144.0f)),
                          ob_ff_add(ob_ff_sc(ob_ff_mul(c2, p), -80.0f),
                                    ob_ff_sc(ob_ff_mul(c2, cs), -4.0f)));
    float2 K2 = ob_ff_add(ob_ff_add(ob_ff_sc(ob_ff_mul(s, s), -27.0f), ob_ff_sc(p, 48.0f)),
                          ob_ff_add(ob_ff_sc(cs, 18.0f), c2));
    float2 t = ob_ff_add(ob_ff_sc(p, 4.0f), ob_ff_sc(c2, -1.0f));
    float2 inner = ob_ff_add(K1, ob_ff_mul(ob_ff_add(K2, ob_ff_sc(Bq, -4.0f)), Bq));
    float2 D = ob_ff_add(ob_ff_sc(ob_ff_mul(p, ob_ff_mul(t, t)), 16.0f), ob_ff_mul(inner, Bq));
    float2 P = ob_ff_add(ob_ff_sc(ob_ff_mul(A_, C_), 8.0f), ob_ff_sc(Bq, -3.0f));
    float2 a2 = ob_ff_mul(A_, A_);
    float2 D0 = ob_ff_add(ob_ff_add(ob_ff_sc(ob_ff_mul(ob_ff_mul(a2, A_), E_), 64.0f),
                                    ob_ff_sc(ob_ff_mul(a2, c2), -16.0f)),
                          ob_ff_add(ob_ff_sc(ob_ff_mul(ob_ff_mul(A_, Bq), C_), 16.0f),
                                    ob_ff_add(ob_ff_sc(ob_ff_mul(a2, Bq), -16.0f),
                                              ob_ff_sc(ob_ff_mul(Bq, Bq), -3.0f))));
    float Dv = D.x + D.y, Pv = P.x + P.y, D0v = D0.x + D0.y;
    *Dout = Dv;
    float R = metal::precise::sqrt(x0 * x0 + y0 * y0);
    if (R + A < 1.0f || R - A > 1.0f || R + 1.0f < B) return 0;
    return (Dv < 0.0f) ? 2 : ((Pv < 0.0f && D0v < 0.0f) ? 4 : 0);
}

// oblate_tau._count: crossings at orbital phase phi (none on the far side)
inline int ob_lg_at(float phi, ORB_ARGS, float A, float B, float cth,
                    float sth, thread float *D) {
    float X, Y, dXp, dYp, dXt[NTH], dYt[NTH];
    bool front;
    ORB_XYD
    ORB_SHAPE
    float x0 = X * cth + Y * sth, y0 = -X * sth + Y * cth;
    // never a circle: f >= f_sw
    int n = ob_lg_cross(x0, y0, A, min(B, A * (1.0f - OB_FSW)), D);
    return front ? n : 0;
}
// a sample of Delta (d1, between d0 and d2) at an extremum near enough
// zero, against the steps beside it, to hide a stretch of other count
inline bool ob_lg_risky(float d0, float d1, float d2) {
    float dl = d1 - d0, dr = d2 - d1;
    float stp = max(fabs(dl), fabs(dr));
    return dl * dr <= 0.0f && stp > 0.0f && fabs(d1) <= 2.0f * stp;
}
"""

# One thread per chain and coarse gap (oblate_tau._large_kinks, written for
# a thread): the gap's _N_SAMPLE-grid neighbours decide whether it is
# refined, depth first, in _N_FINE-way steps to _N_LEVELS levels; along the
# samples in order, each change of the count is searched for its changes in
# turn (8-way sections: the first change, as the graph's), and each extremum
# of Delta near enough zero is refined by golden section, its brackets
# searched the same way. Kinks go to the gap's KPG slots; the caller sorts
# and merges them.
_OB_LG_KINK_SRC = """
    uint g = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    if (y >= (uint)nchain || g >= (uint)NGAP) return;
    uint obase = (y * (uint)NGAP + g) * (uint)KPG;
    for (int q = 0; q < KPG; ++q) out[obase + (uint)q] = INFINITY;
    float av = ain[y];
ORB_LOAD
    float r = rin[y], fl = fin[y], th = thin[y];
    float sth = metal::precise::sin(th), cth = metal::precise::cos(th);
    float sqf = metal::precise::sqrt(1.0f - max(fl, OB_FSW));
    float A = r / sqf, B = r * sqf;
    float lo = st[2u * y], hi = st[2u * y + 1u];
    float pad = 0.02f * (hi - lo) + 1e-9f;
    lo -= pad; hi += pad;
    float span = hi - lo, tol = KTOL * span;
    int nk = 0, next = 0;
    float Dt;

    // the coarse samples g-1 .. g+2
    float cp[4], cD[4];
    int cc[4];
    for (int q = 0; q < 4; ++q) {
        int jj = clamp((int)g - 1 + q, 0, NGAP);
        cp[q] = (jj == NGAP) ? hi : lo + span * (float)jj / (float)NGAP;
        cc[q] = ob_lg_at(cp[q], ORB_PASS, A, B, cth, sth, &Dt);
        cD[q] = Dt;
    }
    bool chg[3];
    for (int q = 0; q < 3; ++q) {
        int jj = (int)g - 1 + q;
        chg[q] = jj >= 0 && jj < NGAP
                 && (cc[q] != cc[q + 1] || (cD[q] > 0.0f) != (cD[q + 1] > 0.0f));
    }

    // the stream of samples: (p, c, D) of the last two
    float sp0 = 0.0f, sD0 = 0.0f, sp1 = cp[1], sD1 = cD[1];
    int sc0 = 0, sc1 = cc[1], ns = 1;
    if (g > 0) { sp0 = cp[0]; sD0 = cD[0]; sc0 = cc[0]; ns = 2; }

    // level arrays for the depth-first refinement
    float lp[NLEV][NFINE + 1], lD[NLEV][NFINE + 1];
    int lc[NLEV][NFINE + 1], idx[NLEV];
    int level = -1;
    // and the gap beside an extremum of Delta near enough zero to hide a
    // stretch: a gap may hold several, of which golden section finds one
    bool rk = (g >= 1u && ob_lg_risky(cD[0], cD[1], cD[2]))
              || (g + 1u < (uint)NGAP && ob_lg_risky(cD[1], cD[2], cD[3]));
    bool refine = chg[0] || chg[1] || chg[2] || rk;
    bool done = false;
    float np_ = cp[2], nD = cD[2];
    int nc = cc[2];
    if (refine) {
        level = 0;
        for (int k = 0; k <= NFINE; ++k) {
            float pk = (k == NFINE) ? cp[2] : cp[1] + (cp[2] - cp[1]) * (float)k / (float)NFINE;
            lp[0][k] = pk;
            lc[0][k] = ob_lg_at(pk, ORB_PASS, A, B, cth, sth, &Dt);
            lD[0][k] = Dt;
        }
        idx[0] = 0;
    }
    while (!done) {
        // the next sample along the gap
        if (level < 0) {
            if (refine) break;                 // its samples are all out
            done = true;                       // the gap's right end, as is
        } else {
            int i = idx[level];
            if (i >= NFINE) {
                --level;
                if (level >= 0) ++idx[level];
                continue;
            }
            bool act = false;
            for (int q = max(i - 1, 0); q <= min(i + 1, NFINE - 1); ++q)
                act = act || lc[level][q] != lc[level][q + 1]
                      || (lD[level][q] > 0.0f) != (lD[level][q + 1] > 0.0f);
            act = act || (i >= 1 && ob_lg_risky(lD[level][i - 1], lD[level][i], lD[level][i + 1]))
                  || (i + 2 <= NFINE
                      && ob_lg_risky(lD[level][i], lD[level][i + 1], lD[level][i + 2]));
            if (act && level + 1 < NLEV) {
                float pa = lp[level][i], pb = lp[level][i + 1];
                ++level;
                for (int k = 0; k <= NFINE; ++k) {
                    float pk = (k == 0) ? pa : ((k == NFINE) ? pb
                               : pa + (pb - pa) * (float)k / (float)NFINE);
                    lp[level][k] = pk;
                    lc[level][k] = ob_lg_at(pk, ORB_PASS, A, B, cth, sth, &Dt);
                    lD[level][k] = Dt;
                }
                idx[level] = 0;
                continue;
            }
            np_ = lp[level][i + 1]; nc = lc[level][i + 1]; nD = lD[level][i + 1];
            ++idx[level];
        }
        // brackets to search: the new gap, and an extremum's two sides
        float bl[3], br[3];
        int bcl[3], bcr[3], nb = 0;
        if (nc != sc1) { bl[0] = sp1; br[0] = np_; bcl[0] = sc1; bcr[0] = nc; nb = 1; }
        if (ns >= 2 && next < NEXT) {
            float dl = sD1 - sD0;
            if (ob_lg_risky(sD0, sD1, nD)) {
                ++next;
                float sg = (dl >= 0.0f) ? 1.0f : -1.0f;
                float a_ = sp0, b_ = np_;
                const float gr = 0.6180339887f;
                float x1 = b_ - gr * (b_ - a_), x2 = a_ + gr * (b_ - a_);
                ob_lg_at(x1, ORB_PASS, A, B, cth, sth, &Dt); float f1 = sg * Dt;
                ob_lg_at(x2, ORB_PASS, A, B, cth, sth, &Dt); float f2 = sg * Dt;
                for (int it = 0; it < NGOLD; ++it) {
                    if (f1 >= f2) {
                        b_ = x2; x2 = x1; f2 = f1;
                        x1 = b_ - gr * (b_ - a_);
                        ob_lg_at(x1, ORB_PASS, A, B, cth, sth, &Dt); f1 = sg * Dt;
                    } else {
                        a_ = x1; x1 = x2; f1 = f2;
                        x2 = a_ + gr * (b_ - a_);
                        ob_lg_at(x2, ORB_PASS, A, B, cth, sth, &Dt); f2 = sg * Dt;
                    }
                }
                float tm = 0.5f * (a_ + b_);
                int ct = ob_lg_at(tm, ORB_PASS, A, B, cth, sth, &Dt);
                if (ct != sc0) { bl[nb] = sp0; br[nb] = tm; bcl[nb] = sc0; bcr[nb] = ct; ++nb; }
                if (ct != nc) { bl[nb] = tm; br[nb] = np_; bcl[nb] = ct; bcr[nb] = nc; ++nb; }
            }
        }
        for (int q = 0; q < nb; ++q) {
            float pl0 = bl[q], pr = br[q];
            int cl = bcl[q], chi = bcr[q];
            for (int rep = 0; rep < NREP && cl != chi && nk < KPG; ++rep) {
                float a_ = pl0, b_ = pr;
                for (int rd = 0; rd < NROUND; ++rd) {
                    // 8-way sections: to the first point whose count is not cl
                    float w = (b_ - a_) / 8.0f, na = b_ - w, nb_ = b_;
                    for (int k = 1; k < 8; ++k) {
                        float pk = a_ + w * (float)k;
                        if (ob_lg_at(pk, ORB_PASS, A, B, cth, sth, &Dt) != cl) {
                            na = a_ + w * (float)(k - 1); nb_ = pk; break;
                        }
                    }
                    a_ = na; b_ = nb_;
                }
                out[obase + (uint)nk] = 0.5f * (a_ + b_);
                ++nk;
                pl0 = min(b_ + tol, pr);
                cl = ob_lg_at(pl0, ORB_PASS, A, B, cth, sth, &Dt);
            }
        }
        sp0 = sp1; sD0 = sD1; sc0 = sc1;
        sp1 = np_; sD1 = nD; sc1 = nc;
        ++ns;
    }
"""


def _lg_kink_kernel(orbit):
    from .oblate_tau import (_KINK_TOL, _N_FINE, _N_GOLD, _N_LEVELS, _N_REP,
                             _N_SAMPLE)
    key = ("obl-lg-kinks", orbit)
    if key not in M._kernels:
        plug = _OB_CONTACT_ORBITS[orbit]

        def fill(src):
            shape = plug.get("shape", "")
            src = (src.replace("    ORB_SHAPE\n",
                               shape + (_TRI_CONTACT_SHAPE if shape else ""))
                      .replace("ORB_ARGS", plug["args"])
                      .replace("ORB_PASS", plug["pass_"])
                      .replace("ORB_XYD", plug["xyd"])
                      .replace("ORB_LOAD\n", plug["load"])
                      .replace("NGAP", str(_N_SAMPLE - 1))
                      .replace("NLEV", str(_N_LEVELS[mx.float32]))
                      .replace("NFINE", str(_N_FINE))
                      .replace("NGOLD", str(_N_GOLD[mx.float32]))
                      .replace("NREP", str(_N_REP))
                      .replace("NROUND", str(_LG_ROUNDS))
                      .replace("NEXT", str(_LG_NEXT))
                      .replace("KPG", str(_LG_KPG))
                      .replace("KTOL", _f(_KINK_TOL[mx.float32]))
                      .replace("NTH", str(plug["nth"]))
                      .replace("NORB_I", str(M.NORB))
                      .replace("NORB_C", f"{M.NORB}u"))
            for k, v in _OB_CONST.items():
                src = src.replace(k, v)
            for marker in ("ORB_", "NGAP", "NLEV", "NFINE", "NGOLD", "NREP",
                           "NROUND", "NEXT", "KPG", "KTOL", "NTH", "NORB"):
                assert marker not in src, f"unexpanded {marker} in kink kernel"
            return src
        hdr = M._HEADER + M._phot_header()
        if orbit in ("ecc", "triecc"):
            hdr += M._ecc_header() + M._subst(_OB_ECC_FN.replace("SOLVE", M._SOLVE))
        hdr += M._subst(_OB_ORBIT_FN)
        if orbit.startswith("tri"):
            hdr += M._subst(_OB_TRI_FN)
        hdr += M._subst(fill(_OB_LG_KINK_FN))
        M._kernels[key] = mx.fast.metal_kernel(
            name=f"mp_olgkinks_{orbit}",
            input_names=["ain"] + plug["inputs"] + ["rin", "fin", "thin", "st", "nchain"],
            output_names=["out"], header=hdr, source=M._subst(fill(_OB_LG_KINK_SRC)))
    return M._kernels[key]


_LG_ROUNDS = 8          # 8-way section rounds: a fine gap to float32's resolution
_LG_NEXT = 8            # extrema of Delta refined per gap
_LG_KPG = 8             # kink slots per gap


def large_kinks_kernel(a, b, r, f, theta, k=None, h=None, ci=None, consts=None,
                       tidal=False, cm=None, law="hybrid2"):
    """``oblate_tau._large_kinks`` in one fp32 kernel launch: (n,
    _N_EVENTS) kink phases, sorted, +inf in unused slots; detached.
    Arguments as contact_offsets_oblate_kernel's."""
    from .exposure import contact_offsets
    from .oblate_tau import (_KINK_TOL, _N_SAMPLE, _merge_kinks, _tidal_bound,
                             _tidal_g)
    a, b, r, f, theta = (mx.stop_gradient(v) for v in (a, b, r, f, theta))
    if not tidal:
        A = r / mx.sqrt(1.0 - f)
    elif k is None:
        A = 1.01 * r * mx.maximum(1.0 + 3.0 * f, 1.0 - f)
    else:
        A = _tidal_bound(r, f, mx.stop_gradient(k * k + h * h))
    n = a.shape[0]
    if k is None:
        orbit, shape = ("tri" if tidal else "circ"), b
        cA = contact_offsets(A, a, b)
    else:
        from .anchored import anchor_constants, pack_orbit_constants
        k, h, ci = (mx.stop_gradient(v) for v in (k, h, ci))
        consts = tuple(mx.stop_gradient(c) for c in
                       (anchor_constants(k, h) if consts is None else consts))
        orbit = "triecc" if tidal else "ecc"
        shape = pack_orbit_constants(k, h, ci, consts=consts)
        if tidal:
            shape = mx.concatenate([shape, (mx.stop_gradient(cm) / a ** 4)[:, None]],
                                   axis=1)
            f = _tidal_g(f)
        cA = M.contact_offsets_anchored_kernel(A, a, b, k, h, ci, consts=consts)
        cA = [cA[:, j] for j in range(4)]
    st = mx.stack([mx.broadcast_to(c, (n,)) for c in (cA[0], cA[3])], axis=1)
    ngap = _N_SAMPLE - 1
    out = _lg_kink_kernel(orbit)(
        inputs=[a, mx.stop_gradient(shape), r, f, theta, st, n],
        output_shapes=[(n, ngap * _LG_KPG)], output_dtypes=[mx.float32],
        grid=(ngap, n, 1), threadgroup=(ngap, 1, 1))[0]
    span = 1.04 * (st[:, 1] - st[:, 0]) + 2e-9          # the kernel's padded window
    kk = mx.sort(out, axis=-1)
    return mx.stop_gradient(_merge_kinks(kk, (_KINK_TOL[mx.float32] * span)[:, None]))


# ---------------------------------------------------------------------------
# secondary eclipses: a uniform oblate planet behind the star
# ---------------------------------------------------------------------------
#
# The visible fraction minus 1 is minus the area of the outline inside the
# star's disc over pi r^2 (oblate_tau._eclipse_graph). That area is the
# uniform generator of ob_eval, occ[0], and needs only the limb crossings:
# no pole levels, so one quartic per point where a transit solves one per
# pole as well. The solve is the transit's (ob_crossings, ob_arcs, built
# with the same fast transcendentals); the live part below is ob_eval's
# n = 0 term written out, templated the same way for its tangents. Below
# f_sw the value is the sphere's (metal_eclipse.mp_ecl_vis) and d/df comes
# from the ellipse at f = f_sw, as ob_cols_bd's. The orbit plug-ins are
# _OB_ORBITS' circular and eccentric ones; exposure is none or
# supersampling (the contact rule's kernels follow).

_ECL_OB_FN = r"""
struct ob_ecl_fz { int regime; float lo, hi, dth; };   // ob_frozen's first part

// ob_solve without the pole levels
inline void ob_ecl_solve(float x0, float y0, float A, float B,
                         thread ob_ecl_fz &fz) {
    fz.regime = 0;
    fz.lo = 0.0f; fz.hi = 0.0f; fz.dth = 0.0f;
    float d = metal::precise::sqrt(x0 * x0 + y0 * y0);
    if (d - A >= 1.0f) return;
    if (d + A < 1.0f) { fz.regime = 1; return; }
    float2 S1 = float2(A * x0, -(B * y0));
    float S2 = 0.25f * (A * A - B * B);
    float pa, pb;
    float2 z[4];
    int cnt = ob_crossings(x0, y0, A, B, ob_use_ferrari(S1, S2), &pa, &pb, z);
    if (cnt == 2) {
        fz.regime = 2;
        ob_arcs(x0, y0, A, B, pa, pb, &fz.lo, &fz.hi, &fz.dth);
    } else if (d < 1.0f) {
        fz.regime = 1;
    }
}

// the area of the ellipse inside the disc: ob_eval's occ[0]
template <typename T>
inline T ob_ecl_area(T x0, T y0, T A, T B, thread const ob_ecl_fz &fz,
                     float x0f, float y0f, float Af, float Bf) {
    if (fz.regime == 0) return T(0.0f);
    T K0 = A * B;
    if (fz.regime == 1) return MP_PI * K0;
    float lo = fz.lo, hi = fz.hi;
    float mid = 0.5f * (lo + hi), hlf = 0.5f * (hi - lo);
    float cl = metal::precise::cos(lo), sl = metal::precise::sin(lo);
    float ch = metal::precise::cos(hi), sh = metal::precise::sin(hi);
    T vlo = (x0f + Af * cl) * (y0 + B * sl) - (y0f + Bf * sl) * (x0 + A * cl);
    T vhi = (x0f + Af * ch) * (y0 + B * sh) - (y0f + Bf * sh) * (x0 + A * ch);
    T v = vlo - vhi;
    T star = fz.dth + (v - t_nograd(v));
    float cm_ = metal::precise::cos(mid), sm_ = metal::precise::sin(mid);
    float sn = metal::precise::sin(hlf);
    // c_1 = K1 = (B x0 / 2, -A y0 / 2): 4 sin(half) Re(c_1 e^{i mid})
    T E = K0 * (hi - lo) + (2.0f * sn) * (B * x0 * cm_ + A * y0 * sm_);
    return 0.5f * (E + star);
}

// the visible fraction - 1 at sky (X, Y)
inline float ob_ecl_vis(float X, float Y, float r, float fl, float cth,
                        float sth, float sqf) {
    if (!(r > 0.0f)) return 0.0f;
    if (fl < OB_FSW) {
        float z = metal::precise::sqrt(max(X * X + Y * Y, KITE_FLOOR));
        float dz, dr;
        return mp_ecl_vis(z, r, &dz, &dr);
    }
    float x0 = X * cth + Y * sth, y0 = -X * sth + Y * cth;
    float A = r / sqf, B = r * sqf;
    ob_ecl_fz fz;
    ob_ecl_solve(x0, y0, A, B, fz);
    return -ob_ecl_area<float>(x0, y0, A, B, fz, x0, y0, A, B) / (MP_PI * r * r);
}

// ... and its gradient g = d/d(X, Y, r, f, theta)
inline float ob_ecl_vis_d(float X, float Y, float r, float fl, float cth,
                          float sth, float sqf, thread float *g) {
    for (int c = 0; c < 5; ++c) g[c] = 0.0f;
    if (!(r > 0.0f)) return 0.0f;
    bool sph = fl < OB_FSW;
    float val = 0.0f;
    if (sph) {
        float z2 = X * X + Y * Y;
        float z = metal::precise::sqrt(max(z2, KITE_FLOOR));
        float dz, dr;
        val = mp_ecl_vis(z, r, &dz, &dr);
        if (z2 > KITE_FLOOR) { g[0] = dz * X / z; g[1] = dz * Y / z; }
        g[2] = dr;
    }
    float sq = sph ? metal::precise::sqrt(1.0f - OB_FSW) : sqf;
    float x0 = X * cth + Y * sth, y0 = -X * sth + Y * cth;
    float A = r / sq, B = r * sq;
    ob_ecl_fz fz;
    ob_ecl_solve(x0, y0, A, B, fz);
    dv ar = ob_ecl_area<dv>(dv(x0, float4(1.0f, 0.0f, 0.0f, 0.0f)),
                            dv(y0, float4(0.0f, 1.0f, 0.0f, 0.0f)),
                            dv(A, float4(0.0f, 0.0f, 1.0f, 0.0f)),
                            dv(B, float4(0.0f, 0.0f, 0.0f, 1.0f)),
                            fz, x0, y0, A, B);
    float s = -1.0f / (MP_PI * r * r);
    float4 t = s * ar.d;
    g[3] = (t.z * A - t.w * B) / (2.0f * sq * sq);
    if (sph) return val;
    val = s * ar.v;
    g[0] = t.x * cth - t.y * sth;
    g[1] = t.x * sth + t.y * cth;
    g[2] = t.z / sq + t.w * sq - 2.0f * val / r;
    g[4] = t.x * y0 - t.y * x0;
    return val;
}
"""

# The visible fraction of an outline beyond the two-crossing domain: the
# area of the ellipse inside the disc as ob_lg_eval's uniform column -- each
# sub-arc on the star (its Fourier sum, or Gauss-Legendre along the arc for
# an outline larger than the star) with its corner term, and half of each
# limb arc inside the ellipse -- needing only the limb crossings. Built
# only into a large planet's eclipse kernels (_ecl_ob_header(large=True)).
_ECL_LG_FN = r"""
struct ob_ecl_lg_fz { bool on; int n; float lp[4]; };

inline void ob_ecl_lg_solve(float x0, float y0, float A, float B,
                            thread ob_ecl_lg_fz &fz) {
    fz.n = 0;
    fz.on = metal::precise::sqrt(x0 * x0 + y0 * y0) - A < 1.0f;
    if (fz.on) fz.n = ob_lg_limb(x0, y0, A, B, fz.lp);
}

template <typename T>
inline T ob_ecl_lg_area(T x0, T y0, T A, T B, thread const ob_ecl_lg_fz &fz,
                        float x0f, float y0f, float Af, float Bf) {
    if (!fz.on) return T(0.0f);
    T K0 = A * B;
    T acc = T(0.0f);
    int n = fz.n;
    int na = (n == 0) ? 1 : n;
    for (int i = 0; i < na; ++i) {
        float lo = (n == 0) ? 0.0f : fz.lp[i];
        float hi = (n == 0) ? MP_TWO_PI : ((i + 1 < n) ? fz.lp[i + 1] : fz.lp[0] + MP_TWO_PI);
        if (!(hi > lo)) continue;
        float mstar = 0.0f;
        for (int t = 0; t < 3; ++t) {
            float ang = lo + OB_LG_SAMPLE[t] * (hi - lo);
            float xs = x0f + Af * metal::precise::cos(ang);
            float ys = y0f + Bf * metal::precise::sin(ang);
            float m = 1.0f - (xs * xs + ys * ys);
            if (t == 0 || fabs(m) > fabs(mstar)) mstar = m;
        }
        if (!(mstar > 0.0f)) continue;
        float mid = 0.5f * (lo + hi), hlf = 0.5f * (hi - lo);
        T E;
        if (Af > 1.0f) {
            const float gx[16] = {-9.894009350e-01f, -9.445750231e-01f, -8.656312024e-01f, -7.554044084e-01f, -6.178762444e-01f, -4.580167777e-01f, -2.816035508e-01f, -9.501250984e-02f, 9.501250984e-02f, 2.816035508e-01f, 4.580167777e-01f, 6.178762444e-01f, 7.554044084e-01f, 8.656312024e-01f, 9.445750231e-01f, 9.894009350e-01f};
            const float gw[16] = {2.715245941e-02f, 6.225352394e-02f, 9.515851168e-02f, 1.246289713e-01f, 1.495959888e-01f, 1.691565194e-01f, 1.826034150e-01f, 1.894506105e-01f, 1.894506105e-01f, 1.826034150e-01f, 1.691565194e-01f, 1.495959888e-01f, 1.246289713e-01f, 9.515851168e-02f, 6.225352394e-02f, 2.715245941e-02f};
            E = T(0.0f);
            for (int j = 0; j < 16; ++j) {
                float ph = lo + hlf * (1.0f + gx[j]);
                float sq = metal::precise::sin(ph), cq = metal::precise::cos(ph);
                E = E + (hlf * gw[j]) * ((x0 + A * cq) * (B * cq) + (y0 + B * sq) * (A * sq));
            }
        } else {
            // c_1 = K1 = (B x0 / 2, -A y0 / 2): 4 sin(half) Re(c_1 e^{i mid})
            float cm_ = metal::precise::cos(mid), sm_ = metal::precise::sin(mid);
            E = K0 * (hi - lo) + (2.0f * metal::precise::sin(hlf)) * (B * x0 * cm_ + A * y0 * sm_);
        }
        float cl = metal::precise::cos(lo), sl = metal::precise::sin(lo);
        float ch = metal::precise::cos(hi), sh = metal::precise::sin(hi);
        T vlo = (x0f + Af * cl) * (y0 + B * sl) - (y0f + Bf * sl) * (x0 + A * cl);
        T vhi = (x0f + Af * ch) * (y0 + B * sh) - (y0f + Bf * sh) * (x0 + A * ch);
        T v = vlo - vhi;
        acc = acc + E + (v - t_nograd(v));
    }
    float th[4];
    for (int i = 0; i < n; ++i)
        th[i] = ob_mod2pi(metal::precise::atan2(
            y0f + Bf * metal::precise::sin(fz.lp[i]),
            x0f + Af * metal::precise::cos(fz.lp[i])));
    ob_lg_sort(th, n);
    for (int i = 0; i < na; ++i) {
        float lo = (n == 0) ? 0.0f : th[i];
        float hi = (n == 0) ? MP_TWO_PI : ((i + 1 < n) ? th[i + 1] : th[0] + MP_TWO_PI);
        if (!(hi > lo)) continue;
        float mk = 0.0f;
        for (int t = 0; t < 3; ++t) {
            float ang = lo + OB_LG_SAMPLE[t] * (hi - lo);
            float u = (metal::precise::cos(ang) - x0f) / Af;
            float w = (metal::precise::sin(ang) - y0f) / Bf;
            float m = 1.0f - (u * u + w * w);
            if (t == 0 || fabs(m) > fabs(mk)) mk = m;
        }
        if (mk > 0.0f) acc = acc + (hi - lo);
    }
    return 0.5f * acc;
}
"""

# ob_ecl_vis and ob_ecl_vis_d on that solve and area (their signatures
# are ob_ecl_solve's and ob_ecl_area's), and every caller of them
_ECL_VIS_START = "// the visible fraction - 1 at sky (X, Y)"
_ECL_LG_RENAMES = (("inline float ob_ecl_vis(", "inline float ob_ecl_vis_lg("),
                   ("inline float ob_ecl_vis_d(", "inline float ob_ecl_vis_d_lg("),
                   ("ob_ecl_fz ", "ob_ecl_lg_fz "),
                   ("ob_ecl_solve(", "ob_ecl_lg_solve("),
                   ("ob_ecl_area<", "ob_ecl_lg_area<"))
_ECL_LG_CALLS = (("ob_ecl_vis(", "ob_ecl_vis_lg("),
                 ("ob_ecl_vis_d(", "ob_ecl_vis_d_lg("))
# the law-free head of _OB_LG_FN: the sort and every limb crossing
_LG_LIMB_END = "// the detached part of one point"


_ECL_OB_HEAD = """
    uint x = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    if (x >= (uint)npts) return;
    uint i = y * (uint)npts + x;

    float tau0 = taui[i];
    float per = perin[y];
    float av  = ain[y];
ORB_LOAD
    float r   = rin[y];
    float fl  = fin[y];
    float th  = thin[y];
    float cth = metal::precise::cos(th), sth = metal::precise::sin(th);
    float sqf = metal::precise::sqrt(1.0f - fl);
    float hw_exp = 0.5f * expt;
    int n_node = (mode == MODE_SUPER) ? max(nsub, 1) : 1;
    // a node whose centre is further from the star's than 1 + the long
    // semi-axis adds exactly nothing (with rounding room; NaN skips it)
    float lim2 = 1.0f + 1.001f * fabs(r) / sqf;
    lim2 *= lim2;
"""

_ECL_OB_FWD = _ECL_OB_HEAD + """
    float X, Y;
    bool front;
    float acc = 0.0f;
    for (int j = 0; j < n_node; ++j) {
ECL_NODE        ORB_XY(tt)
        if (!front && X * X + Y * Y < lim2)
            acc += ob_ecl_vis(X, Y, r, fl, cth, sth, sqf);
    }
    out[i] = acc / (float)n_node;
"""

# per-point gradient in tau; per-chain slots (per, theta..., r, f, theta_sky)
_ECL_OB_VJP = _ECL_OB_HEAD + """
    float ctv = ct[i];
    float X, Y, dXp, dYp;
    float dXt[NTH], dYt[NTH];
    bool front;
    float g[5];
    float p_per = 0.0f, p_r = 0.0f, p_f = 0.0f, p_ts = 0.0f;
    float p_th[NTH];
    for (int k = 0; k < NTH; ++k) p_th[k] = 0.0f;
    float g_tau = 0.0f;
    float cw = ctv / (float)n_node;
    for (int j = 0; j < n_node; ++j) {
ECL_NODE        ORB_XYD(tt)
        if (front || !(X * X + Y * Y < lim2)) continue;
        ob_ecl_vis_d(X, Y, r, fl, cth, sth, sqf, g);
        float dfdtt = (g[0] * dXp + g[1] * dYp) * (MP_TWO_PI / per);
        g_tau += cw * dfdtt;
        p_per += cw * (-dfdtt * tt / per);
        for (int k = 0; k < NTH; ++k) p_th[k] += cw * (g[0] * dXt[k] + g[1] * dYt[k]);
        p_r  += cw * g[2];
        p_f  += cw * g[3];
        p_ts += cw * g[4];
    }
    gtau[i] = g_tau;
    int n_live = TH_LIVE;                     // uniform over the simdgroup
    p_per = metal::simd_sum(p_per);
    for (int k = 0; k < NTH; ++k)
        if (k < n_live) p_th[k] = metal::simd_sum(p_th[k]);
    p_r  = metal::simd_sum(p_r);
    p_f  = metal::simd_sum(p_f);
    p_ts = metal::simd_sum(p_ts);
    if (metal::simd_is_first()) {
        uint ngrp = ((uint)npts + 31u) / 32u;
        uint ob = y * NSLOT_C * ngrp + x / 32u;
        gpar[ob] = p_per;
        for (int k = 0; k < NTH; ++k)
            if (k < n_live) gpar[ob + (1u + (uint)k) * ngrp] = p_th[k];
        gpar[ob + (1u + NTH_U) * ngrp] = p_r;
        gpar[ob + (2u + NTH_U) * ngrp] = p_f;
        gpar[ob + (3u + NTH_U) * ngrp] = p_ts;
    }
"""


def _ecl_ob_header(orbit, large=False):
    """``large``: the general form beyond the two-crossing domain too
    (_ECL_LG_FN); without it the header is exactly what it was."""
    from .metal_eclipse import _ecl_header
    hdr = M._HEADER + M._phot_header() + _ecl_header()
    if orbit in ("ecc", "eccew"):
        hdr += M._ecc_header()
        hdr += M._subst(_OB_ECC_FN.replace("SOLVE", M._SOLVE))
    hdr += M._subst(_OB_ORBIT_FN)
    # the transit's solve section up to its frozen struct, which (with
    # everything after it) is per-law: the crossings need no law
    head = _OB_FN.split(_LIVE_SPLIT)[0]
    head = head[:head.index("// the frozen part of one point")]
    src = head.replace("metal::precise::", "metal::fast::") + _ECL_OB_FN
    for k, v in _OB_CONST.items():
        src = src.replace(k, v)
    assert "HYB_" not in src and "OB_" not in src.replace("ob_", ""), \
        "unexpanded constant in the oblate eclipse header"
    if large:
        lg = _OB_LG_FN[:_OB_LG_FN.index(_LG_LIMB_END)] + _ECL_LG_FN
        vis = _ECL_OB_FN[_ECL_OB_FN.index(_ECL_VIS_START):]
        for old, new in _ECL_LG_RENAMES:
            assert old in vis, old
            vis = vis.replace(old, new)
        lg += vis
        for k, v in _OB_CONST.items():
            lg = lg.replace(k, v)
        assert "HYB_" not in lg
        src += lg
    return hdr + M._subst(src)


def _ecl_ob_src(body: str, orbit: str, large: bool = False) -> str:
    import re
    from .metal_eclipse import _ECL_NODE
    plug = _OB_ORBITS[orbit]
    if large:
        for old, new in _ECL_LG_CALLS:
            body = body.replace(old, new)
        if M._TAU_EDGES in body:              # the contact rule: the kinks
            from .oblate_tau import _N_EVENTS
            assert body.count(M._TAU_EDGES) == 1
            assert body.count(M._TAU_SKIP) == 1
            for old, new in ((M._TAU_EDGES, _LG_EDGES), (M._TAU_SKIP, _LG_SKIP)):
                body = body.replace(old, new.replace(
                    "NKINK_U", f"{_N_EVENTS}u").replace("NKINK", str(_N_EVENTS)))
            assert body.count("for (int iv = 0; iv < 5; ++iv)") == 1
            body = body.replace("for (int iv = 0; iv < 5; ++iv)",
                                f"for (int iv = 0; iv < {_N_EVENTS + 1}; ++iv)")
    nth = plug["nth"]
    s = body.replace("ORB_LOAD\n", plug["load"]).replace("ECL_NODE", _ECL_NODE)
    s = re.sub(r"ORB_XYD\((\w+)\)", lambda m: plug["xyd"].replace("TT", m.group(1)), s)
    s = re.sub(r"ORB_XY\((\w+)\)", lambda m: plug["xy"].replace("TT", m.group(1)), s)
    s = (s.replace("TH_LIVE", plug["live"])
          .replace("NSLOT_C", f"{nth + 4}u")
          .replace("NTH_U", f"{nth}u")
          .replace("NTH", str(nth))
          .replace("NORB_I", str(M.NORB))
          .replace("NORB_C", f"{M.NORB}u"))
    for marker in ("ORB_", "TH_LIVE", "NTH", "NSLOT", "ECL_"):
        assert marker not in s, f"unexpanded {marker} in oblate eclipse kernel"
    return M._tau_src(s)


def _get_ecl_kernels(orbit: str, large: bool = False):
    key = ("obl-ecl", orbit) + (("large",) if large else ())
    if key not in M._kernels:
        hdr = _ecl_ob_header(orbit, large)
        lg = "_lg" if large else ""
        ins = (["taui", "perin", "ain"] + _OB_ORBITS[orbit]["inputs"]
               + ["rin", "fin", "thin", "expt", "mode", "nsub", "npts"])
        M._kernels[key] = (
            mx.fast.metal_kernel(
                name=f"mp_oecl_fwd_{orbit}{lg}", input_names=ins,
                output_names=["out"], header=hdr,
                source=_ecl_ob_src(_ECL_OB_FWD, orbit, large)),
            mx.fast.metal_kernel(
                name=f"mp_oecl_vjp_{orbit}{lg}", input_names=ins[:-1] + ["ct", "npts"],
                output_names=["gtau", "gpar"], header=hdr,
                source=_ecl_ob_src(_ECL_OB_VJP, orbit, large)))
    return M._kernels[key]


def _make_ecl_core(exp_time, mode, n_sub, orbit, large=False):
    """custom_function over the oblate eclipse kernels. Primals: (tau2d,
    period, a, shape, r, f, theta), as _make_core's without weights and
    contacts."""
    key = ("obl-ecl", orbit, float(exp_time), int(mode), int(n_sub)) + (
        ("large",) if large else ())
    if key in M._tau_cores:
        return M._tau_cores[key]
    nth = _OB_ORBITS[orbit]["nth"]
    nslot = nth + 4

    @mx.custom_function
    def core(tau2d, period, a, shape, r, f, theta):
        n, m = tau2d.shape
        k = _get_ecl_kernels(orbit, large)[0]
        return k(inputs=[tau2d, period, a, shape, r, f, theta, exp_time, mode,
                         n_sub, int(m)],
                 output_shapes=[(n, m)], output_dtypes=[mx.float32],
                 grid=(m, n, 1), threadgroup=(256, 1, 1))[0]

    @core.vjp
    def _vjp(primals, cotangent, output):
        ct = cotangent if isinstance(cotangent, mx.array) else cotangent[0]
        tau2d = primals[0]
        n, m = tau2d.shape
        cols = (m + 31) // 32
        k = _get_ecl_kernels(orbit, large)[1]
        gtau, gpar = k(
            inputs=[*primals, exp_time, mode, n_sub, ct, int(m)],
            output_shapes=[(n, m), (n, nslot, cols)],
            output_dtypes=[mx.float32] * 2, init_value=0.0,
            grid=(m, n, 1), threadgroup=(256, 1, 1))
        g = mx.sum(gpar, axis=2)
        if orbit == "circ":
            g_shape = g[:, 2]
        else:
            g_shape = mx.zeros((n, M.NORB), dtype=g.dtype)
            g_shape[:, mx.array(M._ECC_TH_COLS)] = g[:, 2:1 + nth]
        return (gtau, g[:, 0], g[:, 1], g_shape, g[:, 1 + nth], g[:, 2 + nth],
                g[:, 3 + nth])

    M._tau_cores[key] = core
    return core


def eclipse_vis_oblate_kernel(tau2d, per_c, a_c, b_c, r_c, f_c, th_c, k=None,
                              h=None, ew=False, exp_time=0.0,
                              mode=M._INT_NONE, n_sub=1, large=False):
    """The fp32 kernel route of ``oblate_tau._eclipse_graph`` with an
    exposure rule (none, or ``n_sub`` uniform nodes over ``exp_time`` for
    mode metal._INT_SUPER): canonical (n,) parameters in, (n, m) out,
    outside the domain not masked (the caller's). ``ew``: (k, h) hold
    (e, w) (oblate_tau._orbit_consts). ``large``: the general form beyond
    the two-crossing domain."""
    if not (mode == M._INT_SUPER and exp_time != 0.0 and n_sub > 1):
        mode, exp_time, n_sub = M._INT_NONE, 0.0, 1
    if k is None:
        orbit, shape = "circ", b_c
    else:
        from .anchored import pack_orbit_constants
        from .oblate_tau import _orbit_consts
        ci, consts = _orbit_consts(a_c, b_c, k, h, ew)
        shape = pack_orbit_constants(None, None, ci, consts=consts)
        orbit = "eccew" if ew else "ecc"
    core = _make_ecl_core(exp_time, mode, n_sub, orbit, large)
    return core(tau2d, per_c, a_c, shape, r_c, f_c, th_c)


# The contact rule, as metal_eclipse's for a sphere: the eclipse is the
# transit of the orbit turned by pi at the time since mid-eclipse, and the
# outline, symmetric about its centre, overlaps the star the same seen from
# either side, so the _OB_ORBITS plug-ins run on the turned orbit and
# ob_ecl_vis takes its sky position as it stands. The contacts are the
# turned transit's oblate ones (contact_offsets_oblate_kernel), detached;
# the shift's period and dev partials are added as there.

_ECL_OB_C_HEAD = """
    uint x = thread_position_in_grid.x;
    uint y = thread_position_in_grid.y;
    if (x >= (uint)npts) return;
    uint i = y * (uint)npts + x;

    float per = perin[y];
    float dev = devin[y];
    // the time since this point's own mid-eclipse, within half a period
    float dt0 = (taui[i] - 0.5f * per) - per * dev;
    float nep = metal::rint(dt0 / per);
    float tau0 = dt0 - per * nep;
    float av  = ain[y];
ORB_LOAD
    float r   = rin[y];
    float fl  = fin[y];
    float th  = thin[y];
    float cth = metal::precise::cos(th), sth = metal::precise::sin(th);
    float sqf = metal::precise::sqrt(1.0f - fl);
    float hw_exp = 0.5f * expt;
    // a node whose centre is further from the star's than 1 + the long
    // semi-axis adds exactly nothing (with rounding room; NaN skips it)
    float lim2 = 1.0f + 1.001f * fabs(r) / sqf;
    lim2 *= lim2;
""" + M._TAU_SKIP

_ECL_OB_C_FWD = _ECL_OB_C_HEAD + """
    float X, Y;
    bool front;
    if (skip) { out[i] = 0.0f; return; }
""" + M._TAU_EDGES + """
    float A = 0.0f, S = 0.0f;
    for (int iv = 0; iv < 5; ++iv) {
        float lo = edge[iv], hi = edge[iv + 1];
        float mid = 0.5f * (lo + hi), hw = 0.5f * (hi - lo);
        for (int j = 0; j < ngl; ++j) {
            float w = hw * wg[j];
            float tt = mid + hw * xg[j];
            // a node of zero weight adds exactly nothing: skip its evaluation
            front = false;
            if (w != 0.0f) { ORB_XY(tt) }
            if (front && X * X + Y * Y < lim2)
                A += w * ob_ecl_vis(X, Y, r, fl, cth, sth, sqf);
            S += w;
        }
    }
    out[i] = (S > 0.0f) ? (A / S) : 0.0f;
"""

# per-point gradient in tau; per-chain slots (per, theta..., r, f,
# theta_sky, dev)
_ECL_OB_C_VJP = _ECL_OB_C_HEAD + """
    float ctv = ct[i];
    float X, Y, dXp, dYp;
    float dXt[NTH], dYt[NTH];
    bool front;
    float g[5];
    float p_per = 0.0f, p_r = 0.0f, p_f = 0.0f, p_ts = 0.0f;
    float p_th[NTH];
    for (int k = 0; k < NTH; ++k) p_th[k] = 0.0f;
    float g_tau = 0.0f;
    if (skip) {
        // the quotient gives ctv * (+0): match its sign
        float zc = ctv * 0.0f;
        g_tau = zc;  p_per = zc;  p_r = zc;  p_f = zc;  p_ts = zc;
        for (int k = 0; k < NTH; ++k) p_th[k] = zc;
    } else {
""" + M._TAU_EDGES + """
        float A = 0.0f, S = 0.0f, dA = 0.0f, dS = 0.0f;
        float a_per = 0.0f, a_r = 0.0f, a_f = 0.0f, a_ts = 0.0f;
        float a_th[NTH];
        for (int k = 0; k < NTH; ++k) a_th[k] = 0.0f;
        for (int iv = 0; iv < 5; ++iv) {
            float lo = edge[iv], hi = edge[iv + 1];
            float dlo = dedge[iv], dhi = dedge[iv + 1];
            float mid = 0.5f * (lo + hi), hw = 0.5f * (hi - lo);
            float dmid = 0.5f * (dlo + dhi), dhw = 0.5f * (dhi - dlo);
            for (int j = 0; j < ngl; ++j) {
                float w = hw * wg[j];
                float dw = dhw * wg[j];
                float tt = mid + hw * xg[j];
                float dtt = dmid + dhw * xg[j];
                front = false;
                if (w != 0.0f || dw != 0.0f) { ORB_XYD(tt) }
                float f = 0.0f, dfdtt = 0.0f;
                if (front && X * X + Y * Y < lim2) {
                    f = ob_ecl_vis_d(X, Y, r, fl, cth, sth, sqf, g);
                    dfdtt = (g[0] * dXp + g[1] * dYp) * (MP_TWO_PI / per);
                    a_per += w * (-dfdtt * tt / per);
                    for (int k = 0; k < NTH; ++k)
                        a_th[k] += w * (g[0] * dXt[k] + g[1] * dYt[k]);
                    a_r  += w * g[2];
                    a_f  += w * g[3];
                    a_ts += w * g[4];
                }
                A += w * f;   S += w;
                dA += dw * f + w * dfdtt * dtt;
                dS += dw;
            }
        }
        if (S > 0.0f) {
            float inv = 1.0f / S;
            g_tau = ctv * (dA * S - A * dS) * inv * inv;
            p_per = ctv * a_per * inv;
            for (int k = 0; k < NTH; ++k) p_th[k] = ctv * a_th[k] * inv;
            p_r  = ctv * a_r * inv;
            p_f  = ctv * a_f * inv;
            p_ts = ctv * a_ts * inv;
        }
    }
    // the shift tau0 = tau - P (1/2 + dev + nep)
    p_per -= (0.5f + dev + nep) * g_tau;
    float p_dev = -per * g_tau;
    gtau[i] = g_tau;
    int n_live = TH_LIVE;                     // uniform over the simdgroup
    p_per = metal::simd_sum(p_per);
    for (int k = 0; k < NTH; ++k)
        if (k < n_live) p_th[k] = metal::simd_sum(p_th[k]);
    p_r  = metal::simd_sum(p_r);
    p_f  = metal::simd_sum(p_f);
    p_ts = metal::simd_sum(p_ts);
    p_dev = metal::simd_sum(p_dev);
    if (metal::simd_is_first()) {
        uint ngrp = ((uint)npts + 31u) / 32u;
        uint ob = y * NSLOT_C * ngrp + x / 32u;
        gpar[ob] = p_per;
        for (int k = 0; k < NTH; ++k)
            if (k < n_live) gpar[ob + (1u + (uint)k) * ngrp] = p_th[k];
        gpar[ob + (1u + NTH_U) * ngrp] = p_r;
        gpar[ob + (2u + NTH_U) * ngrp] = p_f;
        gpar[ob + (3u + NTH_U) * ngrp] = p_ts;
        gpar[ob + (4u + NTH_U) * ngrp] = p_dev;
    }
"""


def _ecl_ob_c_src(body: str, orbit: str, large: bool = False) -> str:
    # one more slot than _ecl_ob_src's, for dev
    nth = _OB_ORBITS[orbit]["nth"]
    return _ecl_ob_src(body.replace("NSLOT_C", f"{nth + 5}u"), orbit, large)


def _get_ecl_contact_kernels(orbit: str, large: bool = False):
    key = ("obl-ecl-contact", orbit) + (("large",) if large else ())
    if key not in M._kernels:
        hdr = _ecl_ob_header(orbit, large)
        lg = "_lg" if large else ""
        ins = (["taui", "perin", "ain"] + _OB_ORBITS[orbit]["inputs"]
               + ["rin", "fin", "thin", "devin", "cs", "xg", "wg", "expt",
                  "ngl", "npts"])
        M._kernels[key] = (
            mx.fast.metal_kernel(
                name=f"mp_oeclc_fwd_{orbit}{lg}", input_names=ins,
                output_names=["out"], header=hdr,
                source=_ecl_ob_c_src(_ECL_OB_C_FWD, orbit, large)),
            mx.fast.metal_kernel(
                name=f"mp_oeclc_vjp_{orbit}{lg}", input_names=ins[:-1] + ["ct", "npts"],
                output_names=["gtau", "gpar"], header=hdr,
                source=_ecl_ob_c_src(_ECL_OB_C_VJP, orbit, large)))
    return M._kernels[key]


def _make_ecl_contact_core(exp_time, n_gl, orbit, large=False):
    """custom_function over the contact-rule oblate eclipse kernels.
    Primals: (tau2d, period, a, shape, r, f, theta, dev, cs), ``shape`` the
    turned orbit's, ``dev`` occultation_offset - 1/2, ``cs`` the turned
    transit's detached contact times."""
    key = ("obl-ecl-contact", orbit, float(exp_time), int(n_gl)) + (
        ("large",) if large else ())
    if key in M._tau_cores:
        return M._tau_cores[key]
    from .exposure import gauss_legendre
    xg_np, wg_np = gauss_legendre(n_gl)
    nth = _OB_ORBITS[orbit]["nth"]
    nslot = nth + 5

    def _static(dtype):
        return mx.array(xg_np, dtype=dtype), mx.array(wg_np, dtype=dtype)

    @mx.custom_function
    def core(tau2d, period, a, shape, r, f, theta, dev, cs):
        n, m = tau2d.shape
        xg, wg = _static(tau2d.dtype)
        k = _get_ecl_contact_kernels(orbit, large)[0]
        return k(inputs=[tau2d, period, a, shape, r, f, theta, dev, cs, xg, wg,
                         exp_time, int(n_gl), int(m)],
                 output_shapes=[(n, m)], output_dtypes=[mx.float32],
                 grid=(m, n, 1), threadgroup=(256, 1, 1))[0]

    @core.vjp
    def _vjp(primals, cotangent, output):
        ct = cotangent if isinstance(cotangent, mx.array) else cotangent[0]
        tau2d = primals[0]
        n, m = tau2d.shape
        cols = (m + 31) // 32
        xg, wg = _static(tau2d.dtype)
        k = _get_ecl_contact_kernels(orbit, large)[1]
        gtau, gpar = k(
            inputs=[*primals, xg, wg, exp_time, int(n_gl), ct, int(m)],
            output_shapes=[(n, m), (n, nslot, cols)],
            output_dtypes=[mx.float32] * 2, init_value=0.0,
            grid=(m, n, 1), threadgroup=(256, 1, 1))
        g = mx.sum(gpar, axis=2)
        if orbit == "circ":
            g_shape = g[:, 2]
        else:
            g_shape = mx.zeros((n, M.NORB), dtype=g.dtype)
            g_shape[:, mx.array(M._ECC_TH_COLS)] = g[:, 2:1 + nth]
        return (gtau, g[:, 0], g[:, 1], g_shape, g[:, 1 + nth], g[:, 2 + nth],
                g[:, 3 + nth], g[:, 4 + nth], mx.zeros_like(primals[-1]))

    M._tau_cores[key] = core
    return core


def eclipse_vis_oblate_contact_kernel(tau2d, per_c, a_c, b_c, r_c, f_c, th_c,
                                      k=None, h=None, ew=False, exp_time=0.0,
                                      n_gl=5, large=False):
    """The fp32 kernel route of the contact rule for an oblate planet's
    eclipse: canonical (n,) parameters in, the visible fraction minus 1,
    (n, m), averaged over each exposure, out; outside the domain not masked
    (the caller's). ``ew``: (k, h) hold (e, w) (oblate_tau._orbit_consts).
    ``large``: the general form beyond the two-crossing domain, the
    exposures split at the turned transit's kinks (large_kinks_kernel)."""
    n = tau2d.shape[0]
    solve = large_kinks_kernel if large else contact_offsets_oblate_kernel
    if k is None:
        orbit, shape = "circ", b_c
        dev = mx.zeros_like(per_c)
        cs = solve(a_c, b_c, r_c, f_c, th_c)
    else:
        from .anchored import pack_orbit_constants
        from .oblate_tau import _eclipse_turned
        dev, ci, turned, b_occ, kc, hc = _eclipse_turned(a_c, b_c, k, h, ew)
        shape = pack_orbit_constants(None, None, ci, consts=turned)
        cs = solve(a_c, b_occ, r_c, f_c, th_c, kc, hc, ci, consts=turned)
        orbit = "eccew" if ew else "ecc"
    cs = mx.stop_gradient(cs * (per_c / (2.0 * math.pi))[:, None])
    core = _make_ecl_contact_core(exp_time, n_gl, orbit, large)
    return core(tau2d, per_c, a_c, shape, r_c, f_c, th_c, dev, cs)


# ---------------------------------------------------------------------------
# per-point access to the device functions (tests and diagnostics)
# ---------------------------------------------------------------------------

_POINT_SRC = """
    uint i = thread_position_in_grid.x;
    if (i >= (uint)npts) return;
    float X = Xi[i], Y = Yi[i], r = ri[i], fl = fi[i], th = ti[i];
    float cth = metal::precise::cos(th), sth = metal::precise::sin(th);
    float sqf = metal::precise::sqrt(1.0f - fl);
    float wct[HYB_NCOL];
    for (int c = 0; c < HYB_NCOL; ++c) wct[c] = wi[(uint)HYB_NCOL * i + (uint)c];
    float Bc[HYB_NCOL], g[5];
    if (grad == 0) {
        ob_cols(X, Y, r, fl, cth, sth, sqf, Bc);
        for (int c = 0; c < 5; ++c) g[c] = 0.0f;
    } else {
        ob_cols_bd(X, Y, r, fl, cth, sth, sqf, wct, Bc, g);
    }
    uint o = (uint)(HYB_NCOL + 5) * i;
    for (int c = 0; c < HYB_NCOL; ++c) out[o + (uint)c] = Bc[c];
    for (int c = 0; c < 5; ++c) out[o + (uint)HYB_NCOL + (uint)c] = g[c];
"""


def _point_cols(X, Y, r, f, theta, law, wct=None, grad=False):
    """The device functions at single points (no orbit, no exposure):
    the shape columns B (n, ncol) and, with ``grad``, the gradient of
    wct . B in (X, Y, r, f, theta) (n, 5). Host arrays in, numpy out."""
    law = get_law(law)
    key = ("obl-point", law.definition)
    if key not in M._kernels:
        M._kernels[key] = mx.fast.metal_kernel(
            name=f"mp_opoint_{_law_tag(law)}",
            input_names=["Xi", "Yi", "ri", "fi", "ti", "wi", "grad", "npts"],
            output_names=["out"],
            header=M._HEADER + M._phot_header() + _ob_header(law),
            source=_POINT_SRC)
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    f32 = lambda v: mx.array(np.broadcast_to(np.asarray(v, np.float32), (n,)).copy())
    nc = law.n_col
    w = np.zeros((n, nc)) if wct is None else np.asarray(wct)
    with mx.stream(mx.gpu):
        out = M._kernels[key](
            inputs=[f32(X), f32(Y), f32(r), f32(f), f32(theta),
                    mx.array(w.astype(np.float32).reshape(-1)), int(grad), n],
            output_shapes=[(n * (nc + 5),)], output_dtypes=[mx.float32],
            grid=(n, 1, 1), threadgroup=(256, 1, 1))[0]
        mx.eval(out)
    out = np.asarray(out, dtype=np.float64).reshape(n, nc + 5)
    return out[:, :nc], out[:, nc:]


# ---------------------------------------------------------------------------
# contacts: one thread per chain (oblate_tau.contact_offsets_oblate)
# ---------------------------------------------------------------------------
#
# The graph version is thousands of tiny MLX operations -- 20-40 ms a call
# whatever the batch -- so the fp32 kernel route solves its contacts here,
# with the same scheme: monotone Newton on the convex q (outer) and M
# (inner) from the outside of each root, the slope by the envelope
# theorem. The circumscribed circle's contacts (the outer starts) come in.

_OB_CONTACT_FN = r"""
// q (kind -1: squared distance to the disc, 0 inside it) or M (kind +1:
// squared largest boundary distance) at phase phi, and d/dphi
inline void ob_q_slope(float phi, ORB_ARGS, float A, float B, float cth,
                       float sth, int kind, thread float *q, thread float *dq) {
    float X, Y, dXp, dYp, dXt[NTH], dYt[NTH];
    bool front;
    ORB_XYD
    ORB_SHAPE
    float x0 = X * cth + Y * sth, y0 = -X * sth + Y * cth;
    float dx0 = dXp * cth + dYp * sth, dy0 = -dXp * sth + dYp * cth;
    float best = (kind > 0) ? -INFINITY : INFINITY, psi = 0.0f;
    for (int k = 0; k < 16; ++k) {
        float p = (float)k * (MP_TWO_PI / 16.0f);
        float xs = x0 + A * metal::precise::cos(p), ys = y0 + B * metal::precise::sin(p);
        float sv = xs * xs + ys * ys;
        if ((kind > 0) ? (sv > best) : (sv < best)) { best = sv; psi = p; }
    }
    for (int k = 0; k < 3; ++k) {
        float sp = metal::precise::sin(psi), cp = metal::precise::cos(psi);
        float xx = x0 + A * cp, yy = y0 + B * sp;
        float d1 = 2.0f * (-xx * A * sp + yy * B * cp);
        float d2 = 2.0f * (A * A * sp * sp - xx * A * cp + B * B * cp * cp - yy * B * sp);
        if (d2 * (float)kind < 0.0f) psi -= d1 / d2;
    }
    float sp = metal::precise::sin(psi), cp = metal::precise::cos(psi);
    float xx = x0 + A * cp, yy = y0 + B * sp;
    *q = xx * xx + yy * yy;
    *dq = 2.0f * (xx * dx0 + yy * dy0);
    if (kind < 0 && (x0 / A) * (x0 / A) + (y0 / B) * (y0 / B) < 1.0f) {
        *q = 0.0f; *dq = 0.0f;
    }
}
// Newton from the outside of the root (side -1 ingress, +1 egress)
inline float ob_newton_contact(float phi, ORB_ARGS, float A, float B,
                               float cth, float sth, int kind, float side,
                               float lim, thread float *g) {
    float q, dq;
    for (int it = 0; it < NCONTACT; ++it) {
        ob_q_slope(phi, ORB_PASS, A, B, cth, sth, kind, &q, &dq);
        float step = (dq * side > 0.0f) ? (q - 1.0f) / dq : 0.0f;
        phi -= clamp(step, -lim, lim);
    }
    ob_q_slope(phi, ORB_PASS, A, B, cth, sth, kind, &q, &dq);
    *g = q;
    return phi;
}
"""

_OB_CONTACT_SRC = """
    uint y = thread_position_in_grid.x;
    if (y >= (uint)nchain) return;
    float av = ain[y];
ORB_LOAD
    float r = rin[y], fl = fin[y], th = thin[y];
    float sth = metal::precise::sin(th), cth = metal::precise::cos(th);
    float sqf = metal::precise::sqrt(1.0f - fl);
    float A = r / sqf, B = r * sqf;
    float lo = st[4u * y], hi = st[4u * y + 3u];
    float lim = max(hi - lo, 1e-12f);
    float g1, g2, g3, g4;
    float c1 = ob_newton_contact(lo, ORB_PASS, A, B, cth, sth, -1, -1.0f, lim, &g1);
    float c4 = ob_newton_contact(hi, ORB_PASS, A, B, cth, sth, -1, 1.0f, lim, &g4);
    bool outer = fabs(g1 - 1.0f) < CTOL && fabs(g4 - 1.0f) < CTOL && c1 < c4;
    if (!outer) { c1 = 0.5f * (lo + hi); c4 = c1; }
    float lim_i = max(c4 - c1, 1e-12f);
    float c2 = ob_newton_contact(c1, ORB_PASS, A, B, cth, sth, 1, -1.0f, lim_i, &g2);
    float c3 = ob_newton_contact(c4, ORB_PASS, A, B, cth, sth, 1, 1.0f, lim_i, &g3);
    bool inner = outer && fabs(g2 - 1.0f) < CTOL && fabs(g3 - 1.0f) < CTOL
                 && c1 <= c2 && c2 < c3 && c3 <= c4;
    if (!inner) { c2 = 0.5f * (c1 + c4); c3 = c2; }
    out[4u * y] = c1; out[4u * y + 1u] = c2;
    out[4u * y + 2u] = c3; out[4u * y + 3u] = c4;
"""

_OB_CONTACT_ORBITS = {
    "circ": dict(args="float av, float bv", pass_="av, bv",
                 xyd="ob_xy_circ_d(phi, MP_TWO_PI, av, bv, &X, &Y, &front, &dXp, &dYp, dXt, dYt);",
                 load="    float bv = bin[y];\n", inputs=["bin"], nth=2),
    "ecc": dict(args="float av, thread const float *o", pass_="av, o",
                xyd="ob_xy_ecc_d(phi, MP_TWO_PI, av, o, &X, &Y, &front, &dXp, &dYp, dXt, dYt, false);",
                load="    float o[NORB_I];\n"
                     "    for (int c = 0; c < NORB_I; ++c) o[c] = orb[y * NORB_C + (uint)c];\n",
                inputs=["orb"], nth=9),
    # the outline at the current phase; the slope leaves out its motion,
    # so a step contracts at about r q / a (oblate_tau's docstring). r2, q
    # and the twist come in the r, f and theta slots
    "tri": dict(args="float av, float bv, float si, float r2, float tq, ob_tw tw",
                pass_="av, bv, si, r2, tq, tw",
                xyd="ob_xy_circ_d(phi, MP_TWO_PI, av, bv, &X, &Y, &front, &dXp, &dYp, dXt, dYt);",
                shape="    float ts_ = dXt[0], tc_ = -dYt[1], ci = bv / av;\n",
                load="    float bv = bin[y];\n"
                     "    float si = ob_si(bv / av), r2 = rin[y], tq = fin[y];\n"
                     "    ob_tw tw = ob_twist(thin[y]);\n",
                inputs=["bin"], nth=2),
    "triecc": dict(args="float av, thread const float *o, float ci, float si, "
                        "float rv, float tQ, float cm, ob_tw tw",
                   pass_="av, o, ci, si, rv, tQ, cm, tw",
                   xyd="ob_xy_ecc_d(phi, MP_TWO_PI, av, o, &X, &Y, &front, &dXp, &dYp, dXt, dYt, false);",
                   shape="    float rr_ = metal::precise::sqrt(X * X + Y * Y);\n"
                         "    float ts_ = X / rr_, tc_ = -Y / rr_;\n"
                         "    float tq, r2, sc_, gp_, Qr_;\n"
                         "    ob_tri_sep(rr_, av, tQ, rv, cm, &tq, &r2, &sc_, &gp_, &Qr_);\n"
                         "    X *= sc_; Y *= ci * sc_; dYp *= ci;\n",
                   load="    float o[NORB_I];\n"
                        f"    for (int c = 0; c < NORB_I; ++c) o[c] = orb[y * {_TRI_STRIDE} + (uint)c];\n"
                        f"    float cm = orb[y * {_TRI_STRIDE} + NORB_C];\n"
                        "    float ci = o[10];\n"
                        "    o[10] = 1.0f;\n"
                        "    float si = ob_si(ci), rv = rin[y], tQ = fin[y];\n"
                        "    ob_tw tw = ob_twist(thin[y]);\n",
                   inputs=["orb"], nth=10),
}


_TRI_CONTACT_SHAPE = """    ob_tri tf;
    float r_, fl_, sq_;
    ob_tri_frame(ts_, tc_, ci, si, tq, r2, tw, tf, &r_, &fl_, &cth, &sth, &sq_);
    A = r_ / sq_;
    B = r_ * sq_;
"""


def _contact_kernel(orbit):
    key = ("obl-contacts", orbit)
    if key not in M._kernels:
        plug = _OB_CONTACT_ORBITS[orbit]

        def fill(src):
            shape = plug.get("shape", "")
            src = (src.replace("    ORB_SHAPE\n",
                               shape + (_TRI_CONTACT_SHAPE if shape else ""))
                      .replace("ORB_ARGS", plug["args"])
                      .replace("ORB_PASS", plug["pass_"])
                      .replace("ORB_XYD", plug["xyd"])
                      .replace("ORB_LOAD\n", plug["load"])
                      .replace("NCONTACT", "10").replace("CTOL", "1e-4f")
                      .replace("NTH", str(plug["nth"]))
                      .replace("NORB_I", str(M.NORB))
                      .replace("NORB_C", f"{M.NORB}u"))
            for marker in ("ORB_", "NCONTACT", "CTOL", "NTH", "NORB"):
                assert marker not in src, f"unexpanded {marker} in contact kernel"
            return src
        hdr = M._HEADER + M._phot_header()
        if orbit in ("ecc", "triecc"):
            hdr += M._ecc_header() + M._subst(_OB_ECC_FN.replace("SOLVE", M._SOLVE))
        hdr += M._subst(_OB_ORBIT_FN)
        if orbit.startswith("tri"):
            hdr += M._subst(_OB_TRI_FN)
        hdr += fill(_OB_CONTACT_FN)
        M._kernels[key] = mx.fast.metal_kernel(
            name=f"mp_ocontacts_{orbit}",
            input_names=["ain"] + plug["inputs"] + ["rin", "fin", "thin", "st", "nchain"],
            output_names=["out"], header=hdr, source=fill(_OB_CONTACT_SRC))
    return M._kernels[key]


def contact_offsets_oblate_kernel(a, b, r, f, theta, k=None, h=None, ci=None,
                                  consts=None, tidal=False, cm=None):
    """``oblate_tau.contact_offsets_oblate`` in one fp32 kernel launch:
    (n, 4) contact phases, detached. Same arguments; with ``tidal``, (r, f,
    theta) hold (r2, q, tw) on a circular orbit, the tau kernels' slots, and
    (rv, q, tw) on an eccentric one, with the offset's coefficient cm."""
    from .exposure import contact_offsets
    from .oblate_tau import _tidal_bound, _tidal_g
    a, b, r, f, theta = (mx.stop_gradient(v) for v in (a, b, r, f, theta))
    if not tidal:
        A = r / mx.sqrt(1.0 - f)
    elif k is None:
        A = 1.01 * r * mx.maximum(1.0 + 3.0 * f, 1.0 - f)
    else:
        A = _tidal_bound(r, f, mx.stop_gradient(k * k + h * h))
    n = a.shape[0]
    if k is None:
        orbit, shape = ("tri" if tidal else "circ"), b
        cA = contact_offsets(A, a, b)
    else:
        from .anchored import anchor_constants, pack_orbit_constants
        k, h, ci = (mx.stop_gradient(v) for v in (k, h, ci))
        consts = tuple(mx.stop_gradient(c) for c in
                       (anchor_constants(k, h) if consts is None else consts))
        orbit = "triecc" if tidal else "ecc"
        shape = pack_orbit_constants(k, h, ci, consts=consts)
        if tidal:
            shape = mx.concatenate([shape, (mx.stop_gradient(cm) / a ** 4)[:, None]],
                                   axis=1)
            f = _tidal_g(f)
        cA = M.contact_offsets_anchored_kernel(A, a, b, k, h, ci, consts=consts)
        cA = [cA[:, j] for j in range(4)]
    st = mx.stack([mx.broadcast_to(c, (n,)) for c in cA], axis=1)
    out = _contact_kernel(orbit)(
        inputs=[a, mx.stop_gradient(shape), r, f, theta, st, n],
        output_shapes=[(n, 4)], output_dtypes=[mx.float32],
        grid=(n, 1, 1), threadgroup=(min(n, 64), 1, 1))[0]
    return mx.stop_gradient(out)
