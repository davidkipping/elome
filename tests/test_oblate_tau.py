"""Oblate planets on an orbit: flux_dev_from_tau(..., f=, theta=).

Sky frame and theta pinned to an independent numpy orbit, and light curves
to an independent quadrature (tests/oblate_oracle.py); per-side
contacts against a dense, independent reference; the exposure rules; f = 0
against the spherical path; fp32 against fp64; gradients against finite
differences in every input; the keyword checks.
"""

import math

import numpy as np
import mlx.core as mx
import pytest

import elome as el
from elome import oblate_tau as OT
from elome.hybrid import hybrid_norms
from elome.metal import _ecc_shape

import oblate_oracle as OR

P, A_RS = 3.45, 8.8
W = {"hybrid2": [0.3, 0.2], "hybrid4": [0.2, 0.2, 0.1, 0.1],
     "hybrid5": [0.2, 0.2, 0.1, 0.1, 0.1]}
TAU = np.linspace(-0.13, 0.13, 321)
EXP = 1800.0 / 86400.0


def flux(tau, b, r, law="hybrid5", **kw):
    out = el.flux_dev_from_tau(tau, P, A_RS, b, r, limb_dark=law,
                               u=kw.pop("u", W[law]), **kw)
    mx.eval(out)
    return np.asarray(out.astype(mx.float32) if out.dtype == mx.float32 else out,
                      dtype=np.float64)


@pytest.mark.parametrize("dtype", [mx.float64, mx.float32], ids=["fp64", "fp32"])
def test_d_df_at_the_sphere(dtype):
    """f = 0 (a prior's edge, a fit's natural start): the value is the
    sphere's, but d/df is the oblate slope, not 0, in both precisions of the
    graph -- against a one-sided difference in fp64."""
    ct = np.random.default_rng(1).normal(size=TAU.size)

    def L(f, dt):
        return mx.sum(mx.array(ct, dtype=dt) * el.flux_dev_from_tau(
            mx.array(TAU, dtype=dt), P, A_RS, 0.3, 0.08, limb_dark="hybrid5",
            u=W["hybrid5"], f=f, theta=0.4))
    with mx.stream(mx.cpu):
        h = 1e-6
        v = [L(x, mx.float64).item() for x in (0.0, h, 2 * h)]
        fd = (-3.0 * v[0] + 4.0 * v[1] - v[2]) / (2 * h)
        g = mx.grad(lambda f: L(f, dtype))(mx.array(0.0, dtype=dtype)).item()
    assert abs(fd) > 1e-5
    assert abs(g - fd) < (1e-6 if dtype == mx.float64 else 1e-4) * abs(fd)


def kh(e, w):
    return math.sqrt(e) * math.cos(w), math.sqrt(e) * math.sin(w)


def cos_i(b, k, h):
    with mx.stream(mx.cpu):
        v = [mx.array(x, dtype=mx.float64) for x in (A_RS, b, k, h)]
        return float(_ecc_shape(*v)[2])


# ---------------------------------------------------------------------------
# sky frame
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("e,w", [(0.0, math.pi / 2), (0.3, 1.0), (0.6, -2.0)])
def test_sky_frame_matches_a_numpy_orbit(e, w):
    """X along the motion at transit, Y across, front = nearer than the
    star: the package's sky frame against a textbook Keplerian orbit."""
    k, h = kh(e, w)
    b = 0.3
    ci = cos_i(b, k, h)
    t = np.linspace(-0.2, 0.2, 41)
    phi = 2 * np.pi * t / P
    with mx.stream(mx.cpu):
        f64 = lambda v: mx.array(v, dtype=mx.float64)
        if e == 0.0:
            X, Y, _, _, front = OT.sky_circular(f64(phi), A_RS, b)
        else:
            from elome.anchored import anchor_constants
            X, Y, _, _, front = OT.sky_anchored(f64(phi), A_RS, ci,
                                                anchor_constants(f64(k), f64(h)))
        X, Y, front = np.asarray(X), np.asarray(Y), np.asarray(front)
    Xr, Yr, fr = OR.sky_position(t, P, A_RS, math.acos(ci), e, w)
    assert np.abs(X - Xr).max() < 1e-13 and np.abs(Y - Yr).max() < 1e-13
    assert np.array_equal(front, fr)


def test_sky_derivatives():
    from elome.anchored import anchor_constants
    k, h = kh(0.4, 0.7)
    with mx.stream(mx.cpu):
        f64 = lambda v: mx.array(v, dtype=mx.float64)
        phi = f64(np.linspace(-0.3, 0.3, 13))
        consts = anchor_constants(f64(k), f64(h))
        for fn in (lambda p: OT.sky_circular(p, A_RS, 0.4),
                   lambda p: OT.sky_anchored(p, A_RS, 0.05, consts)):
            X, Y, dX, dY, _ = fn(phi)
            hstep = 1e-6
            Xp, Yp = fn(phi + hstep)[:2]
            Xm, Ym = fn(phi - hstep)[:2]
            assert np.abs(np.asarray(dX) - np.asarray((Xp - Xm) / (2 * hstep))).max() < 1e-7
            assert np.abs(np.asarray(dY) - np.asarray((Yp - Ym) / (2 * hstep))).max() < 1e-7


# ---------------------------------------------------------------------------
# light curves against the reference
# ---------------------------------------------------------------------------

def reference_curve(tau, law, r, f, theta, inc, e, w):
    """F - 1 from the numpy orbit and the polar-ray quadrature."""
    X, Y, front = OR.sky_position(tau, P, A_RS, inc, e, w)
    x0 = X * math.cos(theta) + Y * math.sin(theta)
    y0 = -X * math.sin(theta) + Y * math.cos(theta)
    A = r / math.sqrt(1 - f)
    out = np.zeros(len(tau))
    near = front & (np.hypot(x0, y0) < 1 + A)
    out[near] = OR.law_flux_dev(law, W[law], x0[near], y0[near], A, A * (1 - f))
    return out


@pytest.mark.parametrize("law", ["hybrid2", "hybrid4", "hybrid5"])
@pytest.mark.parametrize("r,f,theta,b,e,w", [
    (0.1, 0.1, 0.4, 0.3, 0.0, 0.0),
    (0.15, 0.3, 1.0, 0.6, 0.0, 0.0),
    (0.05, 0.5, 2.5, 0.0, 0.0, 0.0),
    (0.12, 0.4, 0.8, 1.02, 0.0, 0.0),            # grazing
    (0.1, 0.3, 2.0, 0.5, 0.3, 1.0),
    (0.08, 0.2, 0.3, 0.2, 0.6, -2.0),
])
def test_light_curve_matches_the_reference(law, r, f, theta, b, e, w):
    kw = dict(f=f, theta=theta, integration="none")
    inc = math.acos(b / A_RS)
    if e > 0:
        k, h = kh(e, w)
        kw.update(secosw=k, sesinw=h)
        inc = math.acos(cos_i(b, k, h))
    got = flux(TAU, b, r, law, **kw)
    ref = reference_curve(TAU, law, r, f, theta, inc, e, w if e > 0 else math.pi / 2)
    assert ref.min() < -1e-4                       # a transit is tested
    assert np.abs(got - ref).max() < 1e-12


# ---------------------------------------------------------------------------
# contacts
# ---------------------------------------------------------------------------

_PSI = np.linspace(0, 2 * np.pi, 1024, endpoint=False)


def _ref_q_M(phi, a, b, e, w, A, B, th):
    """Independent q and M (the numpy orbit), far side inf."""
    k, h = kh(e, w) if e > 0 else (0.0, 0.0)
    inc = math.acos(cos_i(b, k, h)) if e > 0 else math.acos(b / a)
    X, Y, front = OR.sky_position(np.atleast_1d(phi) * P / (2 * np.pi), P, a, inc,
                                  e, w if e > 0 else np.pi / 2)
    c, s = math.cos(th), math.sin(th)
    x0, y0 = X * c + Y * s, -X * s + Y * c
    sv = (x0[:, None] + A * np.cos(_PSI)) ** 2 + (y0[:, None] + B * np.sin(_PSI)) ** 2

    def polish(p):
        for _ in range(6):
            xx, yy = x0 + A * np.cos(p), y0 + B * np.sin(p)
            d1 = 2 * (-xx * A * np.sin(p) + yy * B * np.cos(p))
            d2 = 2 * (A * A * np.sin(p) ** 2 - xx * A * np.cos(p)
                      + B * B * np.cos(p) ** 2 - yy * B * np.sin(p))
            p = p - np.where(d2 != 0, d1 / np.where(d2 != 0, d2, 1), 0)
        return (x0 + A * np.cos(p)) ** 2 + (y0 + B * np.sin(p)) ** 2

    q = np.where((x0 / A) ** 2 + (y0 / B) ** 2 < 1, 0.0, polish(_PSI[sv.argmin(1)]))
    Mx = polish(_PSI[sv.argmax(1)])
    return np.where(front, q, np.inf), np.where(front, Mx, np.inf)


def _ref_contacts(a, b, e, w, A, B, th):
    grid = np.linspace(-0.6, 0.6, 12001)
    q, Mx = _ref_q_M(grid, a, b, e, w, A, B, th)
    out = []
    for vals, which in ((q, 0), (Mx, 1)):
        sg = np.sign(vals - 1)
        roots = []
        for j in np.nonzero(np.diff(sg) != 0)[0]:
            lo, hi, slo = grid[j], grid[j + 1], sg[j]
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if np.sign(_ref_q_M(mid, a, b, e, w, A, B, th)[which][0] - 1) == slo:
                    lo = mid
                else:
                    hi = mid
            roots.append(0.5 * (lo + hi))
        out.append(roots)
    return out


def _contact_cases():
    rng = np.random.default_rng(4)
    rows = []
    for n in range(40):
        r = rng.uniform(0.02, 0.3)
        f = rng.choice([0.01, 0.1, 0.3, 0.5])
        r = min(r, 0.95 * (1 - f) ** 1.5)
        A = r / math.sqrt(1 - f)
        e = 0.0 if n % 2 == 0 else rng.uniform(0.05, 0.6)
        w = rng.uniform(-np.pi, np.pi)
        b = rng.uniform(1 - A, 1 + A) if n % 3 == 0 else rng.uniform(0, 1 + A)
        rows.append((b, r, f, rng.uniform(0, np.pi), e, w))
    # a tilted graze 3e-4 inside tangency, whose outer contacts are both
    # before conjunction (-0.0146, -0.0087), and a planet that misses
    rows += [(1.167483, 0.15, 0.5, math.pi / 4, 0.0, 0.0),
             (1.4, 0.1, 0.3, 0.5, 0.0, 0.0)]
    return np.array(rows).T


@pytest.mark.parametrize("dtype", [mx.float64, mx.float32], ids=["fp64", "fp32"])
def test_contacts_match_a_dense_reference(dtype):
    b, r, f, th, e, w = _contact_cases()
    k, h = np.sqrt(e) * np.cos(w), np.sqrt(e) * np.sin(w)
    stream = mx.cpu if dtype == mx.float64 else mx.default_device()
    with mx.stream(stream):
        arr = lambda v: mx.array(np.broadcast_to(v, b.shape).copy(), dtype=dtype)
        ci = _ecc_shape(arr(A_RS), arr(b), arr(k), arr(h))[2]
        circ = OT.contact_offsets_oblate(arr(A_RS), arr(b), arr(r), arr(f), arr(th))
        ecc = OT.contact_offsets_oblate(arr(A_RS), arr(b), arr(r), arr(f), arr(th),
                                        arr(k), arr(h), ci)
        mx.eval(*circ, *ecc)
        cv = lambda c: np.asarray(c.astype(mx.float32) if dtype == mx.float32 else c,
                                  dtype=np.float64)
        circ = np.stack([cv(c) for c in circ], 1)
        ecc = np.stack([cv(c) for c in ecc], 1)
    tol = 1e-12 if dtype == mx.float64 else 2e-6
    A = r / np.sqrt(1 - f)
    B = A * (1 - f)
    seen_same_side = seen_none = seen_graze = False
    for j in range(len(b)):
        got = ecc[j] if e[j] > 0 else circ[j]
        assert np.all(np.diff(got) >= 0), j
        outer, inner = _ref_contacts(A_RS, b[j], e[j], w[j], A[j], B[j], th[j])
        if not outer:
            assert got[0] == got[3], j
            seen_none = True
            continue
        assert len(outer) == 2, j
        assert abs(got[0] - outer[0]) < tol and abs(got[3] - outer[1]) < tol, j
        seen_same_side |= outer[0] > 0 or outer[1] < 0
        if len(inner) == 2:
            assert abs(got[1] - inner[0]) < tol and abs(got[2] - inner[1]) < tol, j
        else:
            assert got[1] == got[2] and got[0] <= got[1] <= got[3], j
            seen_graze = True
    assert seen_same_side and seen_none and seen_graze


# ---------------------------------------------------------------------------
# exposures, f -> 0, precision
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("r,f,theta,b,ecc", [
    (0.1, 0.3, 1.0, 0.5, None), (0.1, 0.5, 0.2, 0.0, None),
    (0.12, 0.4, 0.8, 1.02, None), (0.1, 0.3, 2.0, 0.6, (0.4, 0.3))])
def test_contact_rule_converges(r, f, theta, b, ecc):
    """30-minute exposures, 5 Gauss-Legendre nodes per piece, split at the
    oblate contacts: the rule's own floor (~1e-7), against 40 nodes."""
    kw = dict(f=f, theta=theta, exp_time=EXP)
    if ecc:
        kw.update(secosw=ecc[0], sesinw=ecc[1])
    ref = flux(TAU, b, r, n_gl=40, **kw)
    got = flux(TAU, b, r, n_gl=5, **kw)
    assert np.abs(got - ref).max() < 3e-7


@pytest.mark.parametrize("theta", [0.0, 0.7])
@pytest.mark.parametrize("integration,extra", [
    ("none", {}), ("contact", {"exp_time": EXP}),
    ("supersample", {"exp_time": EXP, "n_sub": 7})])
def test_f_zero_is_the_spherical_path(theta, integration, extra):
    obl = flux(TAU, 0.3, 0.1, f=0.0, theta=theta, integration=integration, **extra)
    sph = flux(TAU, 0.3, 0.1, integration=integration, **extra)
    assert np.abs(obl - sph).max() < 1e-16


@pytest.mark.parametrize("integration,extra", [("none", {}), ("contact", {"exp_time": EXP})])
@pytest.mark.parametrize("f", [2e-5, 0.1, 0.4])
def test_fp32_matches_fp64(integration, extra, f):
    kw = dict(f=f, theta=0.9, integration=integration, **extra)
    d64 = flux(TAU, 0.4, 0.1, **kw)
    d32 = flux(TAU.astype(np.float32), 0.4, 0.1, **kw)
    assert np.abs(d32 - d64).max() < 3e-7


def test_out_of_transit_and_far_side_are_exactly_zero():
    tau = np.concatenate([np.linspace(-1.7, -0.2, 50), np.linspace(0.2, 1.7, 50)])
    got = flux(tau, 0.1, 0.1, f=0.3, theta=0.4)
    assert np.array_equal(got, np.zeros_like(got))


def test_ld_basis_identity():
    for law in ("hybrid2", "hybrid4", "hybrid5"):
        kw = dict(f=0.25, theta=0.6, exp_time=EXP)
        B = np.asarray(el.flux_dev_from_tau(TAU, P, A_RS, 0.3, 0.1, limb_dark=law,
                                            ld_basis=True, **kw))
        c = np.concatenate([[1.0], -np.asarray(W[law])])
        got = flux(TAU, 0.3, 0.1, law, **kw)
        assert np.abs(got - (B @ c) / (hybrid_norms(law) @ c)).max() < 1e-16


def test_per_chain_f_and_theta():
    fs, ths = [0.1, 0.3, 0.5], [0.0, 1.0, 2.5]
    rows = flux(np.stack([TAU] * 3), 0.3, 0.1, f=mx.array(fs, dtype=mx.float64),
                theta=mx.array(ths, dtype=mx.float64), exp_time=EXP)
    for j in range(3):
        one = flux(TAU, 0.3, 0.1, f=fs[j], theta=ths[j], exp_time=EXP)
        assert np.abs(rows[j] - one).max() < 1e-16, j


# ---------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------

_NAMES = ["tau", "period", "a", "b", "r", "f", "theta", "w", "secosw", "sesinw"]


def _loss_fn(integration, extra):
    ct = np.random.default_rng(1).normal(size=TAU.shape)

    def loss(tau, period, a, b, r, f, theta, w, k, h):
        out = el.flux_dev_from_tau(tau, period, a, b, r, limb_dark="hybrid4",
                                   u=w, f=f, theta=theta, secosw=k, sesinw=h,
                                   integration=integration, **extra)
        return mx.sum(mx.array(ct, dtype=mx.float64) * out)
    return loss


@pytest.mark.parametrize("integration,extra,tol", [
    ("none", {}, 1e-6),
    ("supersample", {"exp_time": EXP, "n_sub": 5}, 1e-6),
    # contacts are detached split points: FD moves them, autodiff does not,
    # so the two agree to the rule's own error -- measured 1e-5 at 12 nodes,
    # 3e-7 at 40 (both shrink together, parameter by parameter)
    pytest.param("contact", {"exp_time": EXP, "n_gl": 40}, 2e-6,
                 marks=pytest.mark.slow)])
def test_gradients_match_finite_differences(integration, extra, tol):
    loss = _loss_fn(integration, extra)
    x = [TAU, P, A_RS, 0.35, 0.1, 0.3, 0.8, [0.2, 0.2, 0.1, 0.1], 0.3, 0.2]
    with mx.stream(mx.cpu):
        args = [mx.array(np.asarray(v, dtype=np.float64), dtype=mx.float64) for v in x]
        grads = mx.grad(loss, argnums=tuple(range(10)))(*args)
        mx.eval(grads)
        # every perturbation one chain of one call: (tau (n, m), per-chain
        # parameters and (n, 4) weights)
        h = 1e-6
        rows, checks = [], []
        for i, name in enumerate(_NAMES):
            g = np.asarray(grads[i])
            if name == "tau":                       # spot-check a few points
                idx = [60, 120, 160, 200, 260]
            elif name == "w":
                idx = list(range(4))
            else:
                idx = [None]
            for j in idx:
                for s in (h, -h):
                    row = [np.array(v, dtype=np.float64) for v in x]
                    if j is None:
                        row[i] = row[i] + s
                    else:
                        row[i][j] += s
                    rows.append(row)
                checks.append((name, j, float(g) if j is None else float(g[j])))
        cols = [mx.array(np.stack([r[i] for r in rows]), dtype=mx.float64) for i in range(10)]
        ct = mx.array(np.random.default_rng(1).normal(size=TAU.shape), dtype=mx.float64)
        out = el.flux_dev_from_tau(*cols[:5], limb_dark="hybrid4", u=cols[7], f=cols[5],
                                   theta=cols[6], secosw=cols[8], sesinw=cols[9],
                                   integration=integration, **extra)
        vals = np.array(mx.sum(ct * out, axis=-1))
        for c, (name, j, gi) in enumerate(checks):
            fd = (vals[2 * c] - vals[2 * c + 1]) / (2 * h)
            assert abs(gi - fd) <= tol * max(abs(fd), 1.0), (name, j, gi, fd)


@pytest.mark.parametrize("dtype", [mx.float64, mx.float32], ids=["fp64", "fp32"])
def test_gradients_finite_on_a_sweep(dtype):
    """Centre crossings (b = 0), f = 0, theta at 0 and pi/2, grazes, an
    exposure across every contact: every gradient finite."""
    stream = mx.cpu if dtype == mx.float64 else mx.default_device()
    tau = np.linspace(-0.13, 0.13, 257)
    cases = [(0.0, 0.1, 0.3, 0.0), (0.0, 0.1, 0.0, 0.5), (0.4, 0.1, 0.3, math.pi / 2),
             (1.05, 0.15, 0.5, 0.6), (0.9, 0.12, 0.2, 1.3), (0.3, 0.1, 1e-5, 0.2)]
    with mx.stream(stream):
        for b, r, f, th in cases:
            for extra in ({}, {"exp_time": EXP}):
                def loss(r_, f_, th_, b_):
                    return mx.sum(el.flux_dev_from_tau(
                        mx.array(tau, dtype=dtype), P, A_RS, b_, r_,
                        limb_dark="hybrid5", u=W["hybrid5"], f=f_, theta=th_, **extra))
                g = mx.grad(loss, argnums=(0, 1, 2, 3))(
                    *(mx.array(v, dtype=dtype) for v in (r, f, th, b)))
                mx.eval(g)
                for gi in g:
                    assert np.isfinite(np.asarray(gi.astype(mx.float32))).all(), (b, f, th, extra)


# ---------------------------------------------------------------------------
# keywords and the domain
# ---------------------------------------------------------------------------

def test_keyword_errors():
    with pytest.raises(ValueError, match="hybrid law"):
        el.flux_dev_from_tau(TAU, P, A_RS, 0.3, 0.1, 0.4, 0.2, f=0.2)
    with pytest.raises(ValueError, match="pass f= or tidal_q= too"):
        el.flux_dev_from_tau(TAU, P, A_RS, 0.3, 0.1, limb_dark="hybrid4",
                             u=W["hybrid4"], theta=0.3)
    with pytest.raises(ValueError, match="u1/u2"):
        el.flux_dev_from_tau(TAU, P, A_RS, 0.3, 0.1, 0.4, 0.2,
                             limb_dark="hybrid4", f=0.2)
    with pytest.raises(ValueError, match="weights as u="):
        el.flux_dev_from_tau(TAU, P, A_RS, 0.3, 0.1, limb_dark="hybrid4", f=0.2)


def test_domain():
    # beyond r_eff <= (1 - f)^(3/2) a host value takes the general form
    # (tests/test_large_outline.py)
    assert np.isfinite(flux(TAU, 0.3, 0.6, f=0.5)).all()
    with pytest.raises(ValueError, match="flattening"):
        flux(TAU, 0.3, 0.1, f=1.0)
    # array arguments are never read back (mx.compile); NaN outside instead
    got = flux(TAU, 0.3, mx.array(0.6, dtype=mx.float64),
               f=mx.array(0.5, dtype=mx.float64))
    assert np.isnan(got[len(TAU) // 2])


def test_theta_defaults_to_zero():
    a = flux(TAU, 0.3, 0.1, f=0.3)
    b = flux(TAU, 0.3, 0.1, f=0.3, theta=0.0)
    assert np.array_equal(a, b)


def test_contact_offsets_oblate_takes_any_input():
    """The public export follows the package's input conventions (it once
    rejected Python floats, numpy, and fp64 arrays on the GPU stream)."""
    ref = [float(np.asarray(c).ravel()[0]) for c in OT.contact_offsets_oblate(
        *(mx.array([v], dtype=mx.float64) for v in (10.0, 0.3, 0.1, 0.2, 0.5)))]
    for args in [(10.0, 0.3, 0.1, 0.2, 0.5),
                 (np.array([10.0]), 0.3, np.array([0.1]), 0.2, 0.5)]:
        got = el.contact_offsets_oblate(*args)
        assert got[0].dtype == mx.float64
        with mx.stream(mx.cpu):
            assert np.allclose([float(np.asarray(c).ravel()[0]) for c in got], ref,
                               rtol=0, atol=1e-15)
    with mx.stream(mx.default_device()):
        got = el.contact_offsets_oblate(mx.array([10.0], dtype=mx.float64), 0.3, 0.1, 0.2, 0.5)
    assert got[0].dtype == mx.float64
    k, h = 0.3, 0.2
    with mx.stream(mx.cpu):
        ci = float(_ecc_shape(*(mx.array(v, dtype=mx.float64) for v in (10.0, 0.3, k, h)))[2])
    a = el.contact_offsets_oblate(10.0, 0.3, 0.1, 0.2, 0.5, k=k, h=h)
    b = el.contact_offsets_oblate(10.0, 0.3, 0.1, 0.2, 0.5, k=k, h=h, ci=ci)
    with mx.stream(mx.cpu):
        assert np.allclose([float(x) for x in a], [float(x) for x in b], rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="both k and h"):
        el.contact_offsets_oblate(10.0, 0.3, 0.1, 0.2, 0.5, k=0.3)
