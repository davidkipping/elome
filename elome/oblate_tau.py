"""Oblate planets on an orbit: sky positions, contacts, exposures.

``metal.flux_dev_from_tau(..., f=, theta=)`` delegates here. The light
curve is ``oblate.shape_cols_oblate`` at the planet's sky position, put in
its principal frame, and integrated over each exposure as the spherical
path does; this module adds only what the orbit and the exposure need.

**Sky frame.** X along the orbit (the direction of motion at transit), Y
across, both in stellar radii (the convention is pinned by a test against
an independent numpy orbit):

    circular:   X = a sin phi,   Y = -b cos phi,   in front iff cos phi > 0
    eccentric:  X = -u,          Y = -v cos i,     in front iff v > 0

with (u, v) the transit-anchored orbit's sky-plane Cartesians
(``anchored.py``; at e = 0 they reduce to the circular ones). theta is the
sky angle of the planet's long axis from X, and
``oblate.principal_frame(X, Y, theta)`` gives the centre in the planet's
own frame. The far side is replaced by a fixed point well clear of the
star, so it is exactly 0 with zero gradient, as the spherical path's
pushed separation is.

**Contacts, per side.** A tilted ellipse's ingress and egress differ, and a
grazing one can have both outer contacts on one side of conjunction, so
nothing here is mirrored. Along the transit chord (a straight line to
within (duration / period)^2) two functions of phase are convex:

    q(phi) = (distance from the star's centre to the planet's disc)^2
    M(phi) = (largest distance from it to the planet's boundary)^2

The outer contacts are q = 1 and the inner ones M = 1. Newton's method on
a convex function, started on the outside of a root, approaches it
monotonically and never overshoots; so the outer contacts start from the
circumscribed (radius A) circle's contacts, where q >= 1, and the inner
ones from the outer contacts, where M >= 1. The derivatives come from the
envelope theorem: dq/dphi = 2 P* . dc/dphi at the extremal boundary point
P*. Contacts are quadrature split points only -- interior points of a
continuous integrand, detached as the spherical ones are -- so a solve
that has not converged (a near-tangent graze, whose dip is tiny) costs
quadrature accuracy there, never a wrong model. A contact that does not
exist collapses onto a point inside the transit.

**A tidally locked planet** (``tidal_q=``). A triaxial ellipsoid whose
long axis r1 points at the star at every instant, on any orbit, with one
shape parameter q: r1 = r2 (1 + 3 q), r3 = r2 (1 - q) (Correia 2014), and
the radius argument the volumetric (r1 r2 r3)^(1/3). This is ellc's "love"
model (Maxted 2016), term for term:

* q is the shape at the separation a. The volume is fixed and the bulge
  follows the separation r, so q(r) solves

      q (1 + 3 q)(1 - q) = Q (a / r)^3,   Q = h_f R_V^3 / (2 mu a^3)

  with mu = Mp / M*: ellc's q = h_f r2^3 / (2 mu r^3), with r2 from the
  volume. Q is the q of h_f's first-order relation, and only Q reaches the
  shape, so the mass ratio is needed for h_f alone (``tidal_q_from_hf``).
* With ``mass_ratio=``, the ellipsoid's centre moves towards the star by
  ellc's D = r2^5 / (mu a^4) (Chandrasekhar 1933's third-order tide, with
  Delta_3 = 1 and no dependence on the separation), applied to the planet's
  barycentric position, so that the sky position is scaled by
  1 - D / ((1 + mu) r). On a circular orbit that is the same model with
  a -> a - D / (1 + mu) at the same inclination (``_tidal_offset``).

Any ellipsoid projects to an ellipse, so each instant is the oblate problem
with its own (r, f, theta), the outline's shape matrix being

    S = r1^2 e1 e1^T + r2^2 e2' e2'^T + r3^2 e3' e3'^T

with, in the sky frame above and nu the angle along the orbit from
conjunction (phi on a circular orbit; s, c = sin, cos nu; ci, si = cos,
sin i),

    e1 = (-s, ci c), e2 = (c, ci s), e3 = (0, si),
    e2' = e2 cos tw + e3 sin tw, e3' = -e2 sin tw + e3 cos tw.

So nu carries the nose to the star, and the twist tw (``theta=``, 0 in
ellc) turns the other two axes about the nose, in a frame that goes round
with the orbit: r2 along the orbit and r3 along its normal at tw = 0; at
conjunction on an edge-on orbit, tw is the outline's sky angle, as the
oblate theta. Written S / r2^2 = 1 + q T, the factor q comes out of the
whole anisotropy, so f and theta stay well defined through the sphere: the
outline's angle jumps by 90 degrees there as f passes through 0, which the
ellipse does not notice (``tidal_outline``). The contacts solve the same
functions with the shape at the current phase; their Newton slope leaves
out the outline's own motion, so a step contracts at about r q / a rather
than quadratically, and the root is still the true contact.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from . import metal as M
from .dtypes import fp64_on_cpu
from .hybrid import HybridLaw, combine_cols, get_law
from .oblate import (_F_SW, _check_domain, _large_outline, axes,
                     principal_frame, shape_cols_oblate)
from .trig import sincos

__all__ = ["sky_circular", "sky_anchored", "tidal_outline",
           "tidal_q_from_hf", "tidal_hf_from_q",
           "contact_offsets_oblate", "contact_offsets_tidal",
           "flux_dev_from_tau_oblate", "eclipse_dev_from_tau_oblate"]

_TWO_PI = 2.0 * math.pi
_N_PSI = 16              # boundary samples per extremum search
_N_PSI_NEWTON = 3        # Newton steps polishing the sampled extremum
_N_CONTACT = {mx.float64: 14, mx.float32: 10}     # Newton steps in phase
_FAR = 4.0               # far-side stand-in, |(X, Y)| > 1 + A for A < 1
_T2_MIN = 1e-30          # the floor on a locked outline's squared anisotropy
_TIDAL_G_RANGE = (-0.09, 0.6)   # q (1 + 3 q)(1 - q) on its monotonic branch
_TIDAL_OFFSET_MAX = 0.1         # the offset over the periastron distance
# an outline beyond the two-crossing domain (shape_cols_oblate's general
# form): the contact rule splits at its kinks, where its limb-crossing
# count changes (_large_kinks)
_N_SAMPLE = 64                  # count samples per window
_N_LEVELS = {mx.float64: 4, mx.float32: 3}     # rounds of finer samples
_N_FINE = 16                    # each refined gap's subdivisions
_N_ACTIVE = 24                  # gaps refined per round
_N_EXT = 8                      # extrema of Delta refined
_N_GOLD = {mx.float64: 48, mx.float32: 24}     # golden-section steps
_N_REP = 3                      # changes searched per bracket
_KINK_TOL = {mx.float64: 1e-7, mx.float32: 1e-5}   # kinks merged, of the window
_N_EVENTS = 8                   # kinks kept
_N_SECT = 32                    # sections per refinement round
# rounds: a bracket of a gap to ~1e-11 (fp64), ~1e-7 (fp32) of its width,
# far inside a quadrature node's spacing
_N_ROUNDS = {mx.float64: 6, mx.float32: 4}
_K_SPLIT = 4                    # split points per exposure
# beyond the two-crossing domain: one per kink, as many as an outline has
# (the graph cannot read how many fall in one exposure: TransitModel
# compiles it; the kernels skip the empty pieces)
_K_LARGE = _N_EVENTS


def _q_of_g(g, n=8):
    """q on the branch through 0 with q (1 + 3 q)(1 - q) = g, by plain
    Newton: numbers, numpy or MLX, no gradient."""
    q = g / (1.0 + 2.0 * g)
    for _ in range(n):
        q = q - (q * (1.0 + 3.0 * q) * (1.0 - q) - g) / (1.0 + q * (4.0 - 9.0 * q))
    return q


def _long_axis(q):
    """The ellipsoid's longest axis over its volumetric radius."""
    u, v = 1.0 + 3.0 * q, 1.0 - q
    return max(u, v) / (u * v) ** (1.0 / 3.0)


# the q of the g range (-0.1311, 0.4699), and the longest axis inside it
_TIDAL_Q_RANGE = tuple(_q_of_g(g, 60) for g in _TIDAL_G_RANGE)
_TIDAL_LONG_MAX = max(_long_axis(q) for q in _TIDAL_Q_RANGE)


# --------------------------------------------------------------------------
# sky positions
# --------------------------------------------------------------------------

def sky_circular(phi, a, b):
    """(X, Y, dX/dphi, dY/dphi, front) on a circular orbit."""
    s, c = sincos(phi)
    return a * s, -(b * c), a * c, b * s, c > 0.0


def sky_anchored(phi, a, ci, consts):
    """(X, Y, dX/dphi, dY/dphi, front) on the transit-anchored eccentric
    orbit; ``consts`` = ``anchored.anchor_constants(k, h)``. The lines are
    ``anchored.separation_anchored``'s, kept separate so that its compiled
    graphs are untouched."""
    from .anchored import _one_minus_cos, solve_sincos_delta
    e, ecw, esw, es, ec, B1, A2, B2 = consts
    sd, cd = solve_sincos_delta(phi, es, ec)
    omc = _one_minus_cos(sd, cd)
    u = a * (-ecw * omc - B1 * sd)
    v = a * (A2 * cd - B2 * sd - esw)
    D = 1.0 + es * sd - ec * cd            # d delta / d phi = 1 / D
    du = a * (-ecw * sd - B1 * cd) / D
    dv = a * (-A2 * sd - B2 * cd) / D
    return -u, -(v * ci), -du, -(dv * ci), v > 0.0


def _sky(phi, a, b, ecc):
    """``ecc`` is None (circular) or (ci, anchor constants)."""
    if ecc is None:
        return sky_circular(phi, a, b)
    ci, consts = ecc
    return sky_anchored(phi, a, ci, consts)


# --------------------------------------------------------------------------
# a tidally locked planet's outline
# --------------------------------------------------------------------------

def _tidal_pre(ci, tw):
    """tidal_outline's per-set terms, (sin i, and the twist's sin^2, cos^2
    and sin cos): for a caller that evaluates many phases of one set (the
    contact solve)."""
    si = mx.sqrt(mx.maximum(1.0 - ci * ci, 1e-12))
    stw, ctw = sincos(tw)
    return si, stw * stw, ctw * ctw, stw * ctw


def tidal_outline(s, c, ci, rv, q, tw, pre=None):
    """(r, f, theta) of a locked planet's outline, for
    ``shape_cols_oblate`` and ``principal_frame``: the area-equivalent
    radius, the flattening and the long axis's sky angle [rad]. (s, c): sin,
    cos of the angle along the orbit from conjunction; ci = cos i; rv the
    volumetric radius; q in (-1/3, 1); tw the twist about the nose [rad].
    MLX arrays. Differentiable in all of them through q = 0, where f = 0:
    an f and theta taken from S itself are not. ``pre``: _tidal_pre(ci, tw),
    if the caller has it."""
    s2, c2, ci2 = s * s, c * c, ci * ci
    si, sig, chi, kap = _tidal_pre(ci, tw) if pre is None else pre
    # (1 + 3 q)^2 = 1 + q al, (1 - q)^2 = 1 - q be
    al, be = 6.0 + 9.0 * q, 2.0 - q
    Txx = al * s2 - be * sig * c2
    Txy = be * kap * si * c - (al + be * sig) * ci * s * c
    Tyy = (al * ci2 * c2 - be * sig * ci2 * s2 - be * chi * si * si
           + 2.0 * be * kap * ci * si * s)
    m, t1, t2 = 0.5 * (Txx + Tyy), 0.5 * (Txx - Tyy), Txy
    # q has a sign and f has not: at q < 0 the long axis is 90 degrees away
    sgn = mx.where(q >= 0.0, 1.0, -1.0)
    T2 = t1 * t1 + t2 * t2
    round_ = T2 < _T2_MIN                  # a circular outline at any q
    T = mx.sqrt(mx.where(round_, _T2_MIN, T2))
    D = sgn * q * T
    hs = 1.0 + q * m
    Ah, Bh = mx.sqrt(hs + D), mx.sqrt(hs - D)
    f = 2.0 * D / (Ah * (Ah + Bh))
    r = _tidal_r2(rv, q) * mx.sqrt(Ah * Bh)
    th = 0.5 * mx.arctan2(mx.where(round_, 0.0, sgn * t2),
                          mx.where(round_, 1.0, sgn * t1))
    return r, f, th


def _tidal_r2(rv, q):
    """r2, the axis along the orbit, from the volumetric radius."""
    return rv * mx.power((1.0 + 3.0 * q) * (1.0 - q), -1.0 / 3.0)


def _tidal_g(q):
    """q (1 + 3 q)(1 - q): q's volume-corrected form, the quantity that goes
    as the inverse cube of the separation."""
    return q * (1.0 + 3.0 * q) * (1.0 - q)


def _tidal_q_solve(g):
    """q with ``_tidal_g(q)`` = g, on the branch through 0, by Newton under
    stop_gradient and one live step, which gives the exact d/dg."""
    g0 = mx.stop_gradient(g)
    q = g0 / (1.0 + 2.0 * g0)
    for _ in range(5):
        q = q - (_tidal_g(q) - g0) / (1.0 + q * (4.0 - 9.0 * q))
    q = mx.stop_gradient(q)
    return q - (_tidal_g(q) - g) / (1.0 + q * (4.0 - 9.0 * q))


def tidal_q_from_hf(hf, mass_ratio, a, rv):
    """``tidal_q`` from the fluid Love number, by ellc's relation: q =
    h_f r2^3 / (2 mu a^3) with r2 the axis along the orbit, whose form in
    the volumetric radius is the cubic q (1 + 3 q)(1 - q) = h_f R_V^3 /
    (2 mu a^3). mass_ratio = mu = Mp / M*; a and rv in the same unit.
    MLX arrays in, MLX out, differentiable; numbers in, numbers out. The
    cubic has this root only for its right side within _TIDAL_G_RANGE and a
    positive mass ratio: outside, numbers raise and MLX arrays give NaN."""
    lo, hi = _TIDAL_G_RANGE
    if any(isinstance(v, mx.array) for v in (hf, mass_ratio, a, rv)):
        Q = 0.5 * hf / mass_ratio * (rv / a) ** 3
        ok = (Q > lo) & (Q < hi) & (mass_ratio > 0.0)
        return mx.where(ok, _tidal_q_solve(mx.clip(Q, lo, hi)), mx.nan)
    hf, mass_ratio, a, rv = (np.asarray(v, dtype=np.float64)
                             for v in (hf, mass_ratio, a, rv))
    if not np.all(mass_ratio > 0.0):
        raise ValueError(f"mass_ratio must be positive; got {mass_ratio}")
    Q = 0.5 * hf / mass_ratio * (rv / a) ** 3
    if not np.all((Q > lo) & (Q < hi)):
        raise ValueError(
            f"h_f R_V^3 / (2 mu a^3) = {Q} is outside ({lo}, {hi}): no "
            "ellipsoid of this model has that Love number")
    q = _q_of_g(Q, 40)
    return float(q) if q.ndim == 0 else q


def tidal_hf_from_q(q, mass_ratio, a, rv):
    """The inverse of ``tidal_q_from_hf``: 2 mu (a / r2)^3 q."""
    return 2.0 * mass_ratio * (a / rv) ** 3 * _tidal_g(q)


def _tidal_cm(mass_ratio):
    """1 / (mu (1 + mu)), the offset's coefficient, 0 without a mass ratio."""
    pos = mass_ratio > 0.0
    mu = mx.where(pos, mass_ratio, 1.0)
    return mx.where(pos, 1.0 / (mu * (1.0 + mu)), 0.0)


def _tidal_offset(a, b, rv, q, cm):
    """(a, b) with the offset applied: on a circular orbit it is a constant
    scale of the sky position, so the same model at a smaller a and the
    same inclination."""
    r2 = _tidal_r2(rv, q)
    a1 = a - cm * (r2 / a) ** 4 * r2
    return a1, b * a1 / a


def _tidal_instant(phi, a, b, ecc, rv, q, tw, cm, *pre):
    """(X, Y, dX/dphi, dY/dphi, front, r, f, theta): ``_sky`` and the
    outline. On a circular orbit (a, b) already hold the offset. On an
    eccentric one the shape and the offset follow the separation, nu comes
    from the position at cos i = 1, where (X, Y) lies in the orbit's plane;
    the derivatives, for the contacts' slope, leave out the small offset."""
    if ecc is None:
        X, Y, dX, dY, front = sky_circular(phi, a, b)
        s, c = sincos(phi)
        return (X, Y, dX, dY, front,
                *tidal_outline(s, c, b / a, rv, q, tw, pre or None))
    ci, consts = ecc
    X, Y, dX, dY, front = sky_anchored(phi, a, 1.0, consts)
    rr = mx.sqrt(X * X + Y * Y)
    qn = _tidal_q_solve(_tidal_g(q) * (a / rr) ** 3)
    r2 = _tidal_r2(rv, qn)
    sc = 1.0 - cm * (r2 / a) ** 4 * r2 / rr
    return (X * sc, Y * ci * sc, dX, dY * ci, front,
            *tidal_outline(X / rr, -Y / rr, ci, rv, qn, tw, pre or None))


def _tidal_bound(rv, q, e=None):
    """A circle containing every outline at any phase, the offset included
    (it is small next to the 1% added): the ellipsoid's longest axis, at
    periastron on an eccentric orbit."""
    if e is not None:
        q = _tidal_q_solve(_tidal_g(q) / (1.0 - e) ** 3)
    return 1.01 * _tidal_r2(rv, q) * mx.maximum(1.0 + 3.0 * q, 1.0 - q)


# --------------------------------------------------------------------------
# contacts
# --------------------------------------------------------------------------

def _boundary_ext(x0, y0, A, B, kind):
    """(s*, psi*) with s(psi) = (x0 + A cos psi)^2 + (y0 + B sin psi)^2 at
    its minimum (kind = -1) or maximum (+1) over the boundary: the best of
    _N_PSI samples, polished by Newton on ds/dpsi."""
    dt = x0.dtype
    grid = mx.array(np.linspace(0.0, _TWO_PI, _N_PSI, endpoint=False), dtype=dt)
    xs, ys = x0[..., None], y0[..., None]
    sg, cg = sincos(grid)
    sv = (xs + A[..., None] * cg) ** 2 + (ys + B[..., None] * sg) ** 2
    k = mx.argmax(sv, axis=-1) if kind > 0 else mx.argmin(sv, axis=-1)
    psi = mx.take(grid, k)
    for _ in range(_N_PSI_NEWTON):
        sp, cp = sincos(psi)
        xx, yy = x0 + A * cp, y0 + B * sp
        d1 = 2.0 * (-xx * A * sp + yy * B * cp)
        d2 = 2.0 * (A * A * sp * sp - xx * A * cp + B * B * cp * cp - yy * B * sp)
        # only a step toward the extremum sought: d2 must have its sign
        ok = (d2 * kind) < 0.0
        psi = psi - mx.where(ok, d1 / mx.where(ok, d2, 1.0), 0.0)
    sp, cp = sincos(psi)
    return (x0 + A * cp) ** 2 + (y0 + B * sp) ** 2, psi


def _q_and_slope(phi, a, b, ecc, A, B, cth, sth, kind, tidal=None):
    """q (kind = -1: squared distance to the disc, 0 inside it) or M
    (kind = +1: squared largest boundary distance) at phase phi, and its
    phase derivative; ``tidal`` = (rv, q, tw, cm, *pre) replaces the fixed
    outline by the locked planet's at phi, the slope leaving out its
    motion."""
    if tidal is None:
        X, Y, dX, dY, _ = _sky(phi, a, b, ecc)
    else:
        X, Y, dX, dY, _, r, f, th = _tidal_instant(phi, a, b, ecc, *tidal)
        A = r / mx.sqrt(1.0 - f)
        B = A * (1.0 - f)
        sth, cth = sincos(th)
    x0, y0 = X * cth + Y * sth, -X * sth + Y * cth
    dx0, dy0 = dX * cth + dY * sth, -dX * sth + dY * cth
    s, psi = _boundary_ext(x0, y0, A, B, kind)
    sp, cp = sincos(psi)
    slope = 2.0 * ((x0 + A * cp) * dx0 + (y0 + B * sp) * dy0)
    if kind < 0:
        inside = (x0 / A) ** 2 + (y0 / B) ** 2 < 1.0
        s = mx.where(inside, 0.0, s)
        slope = mx.where(inside, 0.0, slope)
    return s, slope


def _newton_contact(phi, a, b, ecc, A, B, cth, sth, kind, side, lim, n,
                    tidal=None):
    """Newton on g(phi) - 1 = 0 from phi, on the outside of the root
    (side -1: ingress, the root lies at larger phi; +1: egress)."""
    for _ in range(n):
        g, dg = _q_and_slope(phi, a, b, ecc, A, B, cth, sth, kind, tidal)
        # outside the root the slope points away from it: dg * side > 0
        ok = (dg * side) > 0.0
        step = mx.where(ok, (g - 1.0) / mx.where(ok, dg, 1.0), 0.0)
        phi = phi - mx.clip(step, -lim, lim)
    g, _ = _q_and_slope(phi, a, b, ecc, A, B, cth, sth, kind, tidal)
    return phi, g


def contact_offsets_oblate(a, b, r, f, theta, k=None, h=None, ci=None,
                           tidal=False, mass_ratio=None):
    """The four contact phases (ingress outer, ingress inner, egress inner,
    egress outer) of an oblate planet, as offsets from mid-transit in
    orbital phase (phi = 2 pi (t - t0) / P); ordered, detached.

    a: a/R*; b: impact parameter at conjunction; r: area-equivalent radius;
    f: flattening; theta: the long axis's sky angle [rad]; (k, h) =
    (secosw, sesinw) for the transit-anchored eccentric orbit, with ci =
    cos i (derived from (a, b, k, h) if omitted). Each argument a Python
    number, a numpy array or an mx.array, broadcast together; the result
    has their broadcast shape. Computed in float64 (on the CPU stream)
    unless every array argument is float32. A missing contact collapses
    onto a point inside the transit (the inner pair of a graze), or all
    four onto one point (no transit). ``tidal``: (r, f, theta) hold
    (rv, q, tw) (``contact_offsets_tidal``), with its ``mass_ratio``.
    """
    if (k is None) != (h is None):
        raise ValueError("pass both k and h (secosw, sesinw), or neither")
    vals = [a, b, r, f, theta] + ([k, h] if k is not None else []) \
        + ([ci] if ci is not None else []) \
        + ([mass_ratio] if mass_ratio is not None else [])
    arrays = [v for v in vals if isinstance(v, mx.array)]
    dt = (mx.float32 if arrays and all(v.dtype == mx.float32 for v in arrays)
          else mx.float64)
    shape = np.broadcast_shapes(*(tuple(v.shape) if isinstance(v, mx.array)
                                  else np.shape(v) for v in vals))
    n = int(np.prod(shape)) if shape else 1

    def norm(v):
        with mx.stream(mx.cpu):
            x = (v.astype(dt) if isinstance(v, mx.array)
                 else mx.array(np.asarray(v, dtype=np.float64), dtype=dt))
            return mx.reshape(mx.broadcast_to(x, shape), (n,))

    checked = tidal and _check_tidal_orbit(a, b, r, f, k, h, ci=ci,
                                           mass_ratio=mass_ratio)
    ctx = mx.stream(mx.cpu) if dt == mx.float64 else _nullctx()
    with ctx:
        a, b, r, f, theta = (norm(v) for v in (a, b, r, f, theta))
        if k is not None:
            k, h = norm(k), norm(h)
            ci = M._ecc_shape(a, b, k, h)[2] if ci is None else norm(ci)
        cm = dom = None
        if tidal:
            mu = norm(0.0 if mass_ratio is None else mass_ratio)
            cm = _tidal_cm(mu)
            dom = _in_tidal_domain(r, f, None if k is None else k * k + h * h,
                                   a, b / a if k is None else ci, mu)
            if k is None:
                a, b = _tidal_offset(a, b, r, f, cm)
        out = _contact_offsets_oblate(a, b, r, f, theta, k, h, ci, tidal=tidal,
                                      cm=cm)
        if tidal and not checked:
            out = tuple(mx.where(dom, c, mx.nan) for c in out)
        return tuple(mx.reshape(c, shape) for c in out)


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def contact_offsets_tidal(a, b, rv, q, theta=0.0, k=None, h=None, ci=None,
                          mass_ratio=None):
    """``contact_offsets_oblate`` for a tidally locked planet of volumetric
    radius rv, shape q and twist theta about its nose [rad]: its four
    contact phases, ordered and detached. Inputs as there; ``mass_ratio``
    as ``flux_dev_from_tau``'s. Outside the model's domain
    (``_tidal_domain``) numbers raise and arrays give NaN."""
    return contact_offsets_oblate(a, b, rv, q, theta, k, h, ci, tidal=True,
                                  mass_ratio=mass_ratio)


def _contact_offsets_oblate(a, b, r, f, theta, k=None, h=None, ci=None,
                            consts=None, tidal=False, cm=None):
    """contact_offsets_oblate's work, on canonical inputs: (n,) mx arrays
    of one dtype on the active stream (the graph, oblate kernels and tests
    call it directly). ``consts``, if given, replaces anchor_constants(k, h)
    -- the (e, w) route. ``tidal``: (r, f, theta) hold (rv, q, tw), with the
    offset's coefficient cm, and (a, b) hold the circular offset already;
    the starts come from ``_tidal_bound``."""
    from .exposure import contact_offsets, contact_offsets_anchored
    a, b, r, f, theta = (mx.stop_gradient(v) for v in (a, b, r, f, theta))
    dt = a.dtype
    if tidal:
        A = _tidal_bound(r, f, None if k is None else
                         mx.stop_gradient(k * k + h * h))
    else:
        A = r / mx.sqrt(1.0 - f)
    B = A * (1.0 - f)
    if k is None:
        ecc = None
        cA = contact_offsets(A, a, b)
    else:
        from .anchored import anchor_constants
        k, h, ci = (mx.stop_gradient(v) for v in (k, h, ci))
        consts = tuple(mx.stop_gradient(c) for c in
                       (anchor_constants(k, h) if consts is None else consts))
        ecc = (ci, consts)
        cA = contact_offsets_anchored(A, a, b, k, h, ci, consts=consts)
    tid = ((r, f, theta, mx.stop_gradient(cm),
            *_tidal_pre(b / a if k is None else ci, theta)) if tidal else None)
    sth, cth = sincos(theta)
    lo, hi = cA[0], cA[3]
    lim = mx.maximum(hi - lo, 1e-12)
    n = _N_CONTACT[dt]
    tol = 1e-8 if dt == mx.float64 else 1e-4

    # Each pair's ingress and egress solves are independent: run them as
    # one stacked (2m,) chain, ingress rows first, which halves the graph.
    # Every op is elementwise or per row, so the bits are the separate
    # solves'.
    m = max(v.shape[0] if v.ndim else 1 for v in
            (a, b, A, B, cth, sth, lo, hi, *(() if ecc is None
                                              else (ecc[0], *ecc[1]))))

    def t2(*vs):
        return mx.concatenate([mx.broadcast_to(v, (m,) + tuple(v.shape[1:]))
                               for v in vs], axis=0)

    a2, b2, A2, B2, cth2, sth2 = (t2(v, v) for v in (a, b, A, B, cth, sth))
    tid2 = None if tid is None else tuple(t2(v, v) for v in tid)
    ecc2 = None if ecc is None else (t2(ecc[0], ecc[0]),
                                     tuple(t2(c, c) for c in ecc[1]))
    side = t2(mx.array(-1.0, dtype=dt), mx.array(1.0, dtype=dt))

    def pair(start, end, kind, lim):
        c, g = _newton_contact(t2(start, end), a2, b2, ecc2, A2, B2, cth2,
                               sth2, kind, side, t2(lim, lim), n, tid2)
        return c[:m], c[m:], g[:m], g[m:]

    c1, c4, g1, g4 = pair(lo, hi, -1, lim)
    outer = (mx.abs(g1 - 1.0) < tol) & (mx.abs(g4 - 1.0) < tol) & (c1 < c4)
    mid = 0.5 * (lo + hi)
    c1, c4 = mx.where(outer, c1, mid), mx.where(outer, c4, mid)

    lim_i = mx.maximum(c4 - c1, 1e-12)
    c2, c3, g2, g3 = pair(c1, c4, 1, lim_i)
    inner = (outer & (mx.abs(g2 - 1.0) < tol) & (mx.abs(g3 - 1.0) < tol)
             & (c1 <= c2) & (c2 < c3) & (c3 <= c4))
    mid = 0.5 * (c1 + c4)
    c2, c3 = mx.where(inner, c2, mid), mx.where(inner, c3, mid)
    return tuple(mx.stop_gradient(c) for c in (c1, c2, c3, c4))


# --------------------------------------------------------------------------
# kinks: an outline beyond the two-crossing domain
# --------------------------------------------------------------------------
#
# A planet larger than the star, or one long enough to cross its limb four
# times, has kinks the four contacts above do not name: the star becoming
# wholly covered, and two crossings becoming four. Each is a change in the
# outline's number of limb crossings, so the contact rule splits there:
# the count is sampled at _N_SAMPLE phases across the window in which the
# outline's circumscribed circle can touch the star, and every change is
# refined to a phase (at most _N_EVENTS), as a ring's outlines are
# (rings_tau). Two changes closer than the sampling step that cancel are
# missed -- a brief 2 -> 4 -> 2 episode, whose effect on an exposure
# average is correspondingly small.

# --------------------------------------------------------------------------
# an outline beyond the two-crossing domain: the contact rule's kinks
# --------------------------------------------------------------------------
#
# The outline P(phi) = (x0 + A cos phi, y0 + B sin phi) crosses the limb
# where |P|^2 = 1, a quartic in u = tan(phi / 2):
#     qa u^4 + qb u^3 + qc u^2 + qb u + qe = 0,
# qa, qe = c0 -+ 2 A x0 + 2 S2, qb = 4 B y0, qc = 2 c0 - 12 S2, with
# c0 = x0^2 + y0^2 + (A^2 + B^2)/2 - 1 and S2 = (A^2 - B^2)/4 (a crossing
# at phi = pi is its root at infinity). Its real roots are the crossings,
# counted in closed form by its discriminant Delta and two invariants:
# Delta < 0, two; Delta > 0 with P < 0 and D0 < 0, four; otherwise none.
# With s = qa + qe, p = qa qe and Bq = qb^2,
#     Delta = 16 p (4 p - qc^2)^2 + K1 Bq + K2 Bq^2 - 4 Bq^3,
#     K1 = -192 p^2 + 144 qc p s - 80 qc^2 p - 4 qc^3 s,
#     K2 = -27 s^2 + 48 p + 18 qc s + qc^2,
#     P = 8 qa qc - 3 Bq,
#     D0 = 64 qa^3 qe - 16 qa^2 qc^2 + 16 qa Bq qc - 16 qa^2 Bq - 3 Bq^2.
# Delta is a small difference of large terms near a tangency: in float32
# the invariants are evaluated in float-float arithmetic from the float32
# coefficients (whose own rounding moves the planet by ~eps, and a kink by
# ~eps of the event), where plain float32 would flicker between counts
# over ~1e-3 of the event.
#
# The count changes at a tangency, where Delta crosses zero -- or touches
# it, at a double tangency of a symmetric transit, four crossings to none.
# A stretch of four crossings briefer than the sampling is a hump of Delta
# just above zero, as wide as the geometry, not the stretch; missing it
# costs ~ the square root of its width (5e-5 d: 1.6e-4), so no fixed
# sampling suffices. The search: _N_SAMPLE samples; then _N_LEVELS rounds
# in which up to _N_ACTIVE gaps with a change of the count or of Delta's
# sign, and their neighbours, get _N_FINE - 1 samples each (the clusters
# of kinks near a symmetric transit); then up to _N_EXT extrema of Delta
# near enough zero to hide a stretch are refined (golden section) and
# added. Each gap whose count changes is searched for its first change,
# again from one _KINK_TOL past each kink found (a double tangency's count
# is decided only to ~sqrt(eps) of it), and kinks closer than _KINK_TOL
# are merged.

def _two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    c = 4097.0 * a                                 # 2^12 + 1: float32's halves
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    (ah, al), (bh, bl) = _split(a), _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _ff(x):
    return x, 0.0 * x


def _ff_add(x, y):
    s, e = _two_sum(x[0], y[0])
    return _two_sum(s, e + (x[1] + y[1]))


def _ff_mul(x, y):
    p, e = _two_prod(x[0], y[0])
    return _two_sum(p, e + (x[0] * y[1] + x[1] * y[0]))


def _ff_scale(x, k):
    """x times a small integer k (exact in float32)."""
    p, e = _two_prod(x[0], k + 0.0 * x[0])
    return _two_sum(p, e + x[1] * k)


def _crossing_invariants(qa, qb, qc, qe, dt):
    """(Delta, P, D0) of the limb quartic; float-float in float32, whose
    high parts are returned."""
    if dt == mx.float64:
        s, p, Bq, c2 = qa + qe, qa * qe, qb * qb, qc * qc
        K1 = -192.0 * p * p + 144.0 * qc * p * s - 80.0 * c2 * p - 4.0 * c2 * qc * s
        K2 = -27.0 * s * s + 48.0 * p + 18.0 * qc * s + c2
        t = 4.0 * p - c2
        D = 16.0 * p * t * t + (K1 + (K2 - 4.0 * Bq) * Bq) * Bq
        P = 8.0 * qa * qc - 3.0 * Bq
        a2 = qa * qa
        D0 = 64.0 * a2 * qa * qe - 16.0 * a2 * c2 + 16.0 * qa * Bq * qc - 16.0 * a2 * Bq \
            - 3.0 * Bq * Bq
        return D, P, D0
    A_, B_, C_, E_ = (_ff(v) for v in (qa, qb, qc, qe))
    add, mul, sc = _ff_add, _ff_mul, _ff_scale
    s, p = _two_sum(qa, qe), _two_prod(qa, qe)
    Bq, c2 = _two_prod(qb, qb), _two_prod(qc, qc)
    cs, cp = mul(C_, s), mul(C_, p)
    K1 = add(add(sc(mul(p, p), -192.0), sc(mul(cp, s), 144.0)),
             add(sc(mul(c2, p), -80.0), sc(mul(c2, cs), -4.0)))
    K2 = add(add(sc(mul(s, s), -27.0), sc(p, 48.0)), add(sc(cs, 18.0), c2))
    t = add(sc(p, 4.0), sc(c2, -1.0))
    inner = add(K1, mul(add(K2, sc(Bq, -4.0)), Bq))
    D = add(sc(mul(p, mul(t, t)), 16.0), mul(inner, Bq))
    P = add(sc(mul(A_, C_), 8.0), sc(Bq, -3.0))
    a2 = mul(A_, A_)
    D0 = add(add(sc(mul(mul(a2, A_), E_), 64.0), sc(mul(a2, c2), -16.0)),
             add(sc(mul(mul(A_, Bq), C_), 16.0),
                 add(sc(mul(a2, Bq), -16.0), sc(mul(Bq, Bq), -3.0))))
    return D[0] + D[1], P[0] + P[1], D0[0] + D0[1]


def _crossings(x0, y0, A, B, dt):
    """(limb crossings of the outline, Delta): the closed-form count above,
    exact away from tangencies (and 0 for an outline wholly inside or
    outside the star, or covering it)."""
    c0 = x0 * x0 + y0 * y0 + 0.5 * (A * A + B * B) - 1.0
    al, S2 = A * x0, 0.25 * (A * A - B * B)
    qa, qe = c0 - 2.0 * al + 2.0 * S2, c0 + 2.0 * al + 2.0 * S2
    qb, qc = 4.0 * (B * y0), 2.0 * c0 - 12.0 * S2
    D, P, D0 = _crossing_invariants(qa, qb, qc, qe, dt)
    n = mx.where(D < 0, 2, mx.where((P < 0) & (D0 < 0), 4, 0))
    R = mx.sqrt(x0 * x0 + y0 * y0)
    none = (R + A < 1.0) | (R - A > 1.0) | (R + 1.0 < B)
    return mx.where(none, 0, n), D


def _lg_geom(phi, a, b, ecc, r, f, cth, sth, dt, tidal=None):
    """The outline at orbital phase phi (0 at mid-transit, on the near
    side): (x0, y0, A, B) in its principal frame and whether it is in
    front; ``tidal`` as _q_and_slope's."""
    if tidal is None:
        X, Y, _, _, front = _sky(phi, a, b, ecc)
    else:
        X, Y, _, _, front, r, f, th = _tidal_instant(phi, a, b, ecc, *tidal)
        sth, cth = sincos(th)
    x0, y0 = X * cth + Y * sth, -X * sth + Y * cth
    A, B = axes(r, mx.maximum(f, _F_SW[dt]))
    return x0, y0, A + 0.0 * x0, B + 0.0 * x0, front


def _count(phi, a, b, ecc, r, f, cth, sth, dt, tidal=None):
    """Limb crossings of the outline at orbital phase phi (none on the far
    side), and Delta there."""
    x0, y0, A, B, front = _lg_geom(phi, a, b, ecc, r, f, cth, sth, dt, tidal)
    n, D = _crossings(x0, y0, A, B, dt)
    return mx.where(front, n, 0), D


def _risky(D):
    """(n, S - 2): the interior samples of D (n, S) at a discrete extremum
    near enough zero, against the steps beside it, to hide a stretch of
    other count (``_add_extrema``)."""
    dl, dr = D[:, 1:-1] - D[:, :-2], D[:, 2:] - D[:, 1:-1]
    step = mx.maximum(mx.abs(dl), mx.abs(dr))
    return (dl * dr <= 0) & (step > 0) & (mx.abs(D[:, 1:-1]) <= 2.0 * step)


def _refine_grid(ph, geo, dt):
    """ph (n, S), sorted, with the finer samples of _N_LEVELS rounds."""
    n = ph.shape[0]
    u = mx.array(np.linspace(0.0, 1.0, _N_FINE + 1)[1:-1], dtype=dt)
    for _ in range(_N_LEVELS[dt]):
        c, D = _count(ph, *geo)
        S = ph.shape[-1]
        chg = (c[:, 1:] != c[:, :-1]) | ((D[:, 1:] > 0) != (D[:, :-1] > 0))
        no = mx.zeros_like(chg[:, :1])
        wide = chg | mx.concatenate([chg[:, 1:], no], axis=-1) \
            | mx.concatenate([no, chg[:, :-1]], axis=-1)
        # and both gaps beside an extremum of Delta near enough zero to
        # hide a stretch (_add_extrema's test): a gap may hold several,
        # of which a golden-section search finds one
        risk = _risky(D)
        wide = wide | mx.concatenate([risk, no], axis=-1) | mx.concatenate([no, risk], axis=-1)
        key = mx.sort(mx.where(wide, mx.arange(S - 1), S), axis=-1)[:, :_N_ACTIVE]
        live = key < S - 1
        j = mx.minimum(key, S - 2)
        gl = mx.take_along_axis(ph[:, :-1], j, axis=-1)
        gr = mx.take_along_axis(ph[:, 1:], j, axis=-1)
        fine = gl[..., None] + (gr - gl)[..., None] * u
        fine = mx.where(live[..., None], fine, ph[:, :1, None])
        ph = mx.sort(mx.concatenate([ph, fine.reshape(n, -1)], axis=-1), axis=-1)
    return ph


def _add_extrema(ph, geo, dt):
    """ph (n, S) plus up to _N_EXT extrema of Delta, golden-section refined:
    those near enough zero, against the steps beside them, to hide a stretch
    of other count -- a parabola through three samples strays from the
    middle one by at most a quarter of the larger step, and the test allows
    twice the step."""
    D = _count(ph, *geo)[1]
    dl, dr = D[:, 1:-1] - D[:, :-2], D[:, 2:] - D[:, 1:-1]
    step = mx.maximum(mx.abs(dl), mx.abs(dr))
    risk = _risky(D)
    prio = mx.where(risk, mx.abs(D[:, 1:-1]) / mx.where(step > 0, step, 1.0), mx.inf)
    idx = mx.argsort(prio, axis=-1)[:, :_N_EXT]
    good = mx.take_along_axis(prio, idx, axis=-1) < mx.inf
    lo = mx.take_along_axis(ph[:, :-2], idx, axis=-1)
    hi = mx.take_along_axis(ph[:, 2:], idx, axis=-1)
    sgn = mx.where(mx.take_along_axis(dl, idx, axis=-1) >= 0, 1.0, -1.0)   # a maximum

    def val(x):
        return sgn * _count(x, *geo)[1]
    g = 0.5 * (math.sqrt(5.0) - 1.0)
    x1, x2 = hi - g * (hi - lo), lo + g * (hi - lo)
    f1, f2 = val(x1), val(x2)
    for _ in range(_N_GOLD[dt]):
        left = f1 >= f2                       # the extremum lies in [lo, x2]
        hi, lo = mx.where(left, x2, hi), mx.where(left, lo, x1)
        y1, y2 = hi - g * (hi - lo), lo + g * (hi - lo)
        new = val(mx.where(left, y1, y2))
        x1, x2 = mx.where(left, y1, x2), mx.where(left, x1, y2)
        f1, f2 = mx.where(left, new, f2), mx.where(left, f1, new)
    tm = mx.where(good, 0.5 * (lo + hi), ph[:, :1])
    return mx.sort(mx.concatenate([ph, tm], axis=-1), axis=-1)


def _large_kinks(a, b, r, f, theta, k=None, h=None, ci=None, consts=None,
                 tidal=False, cm=None):
    """The contact rule's split points for an outline beyond the
    two-crossing domain: (n, _N_EVENTS) phases, sorted, +inf in unused
    slots, detached. Canonical (n,) inputs as _contact_offsets_oblate's."""
    from .exposure import contact_offsets, contact_offsets_anchored
    sg = mx.stop_gradient
    a, b, r, f, theta = (sg(v)[:, None] for v in (a, b, r, f, theta))
    dt = a.dtype
    if tidal:
        A = _tidal_bound(r, f, None if k is None else sg(k * k + h * h)[:, None])
    else:
        A = r / mx.sqrt(1.0 - f)
    if k is None:
        ecc = None
        cA = contact_offsets(A, a, b)
    else:
        from .anchored import anchor_constants
        k, h, ci = (sg(v)[:, None] for v in (k, h, ci))
        consts = tuple(sg(c) if c.ndim == 2 else sg(c)[:, None] for c in
                       (anchor_constants(k, h) if consts is None else consts))
        ecc = (ci, consts)
        cA = contact_offsets_anchored(A, a, b, k, h, ci, consts=consts)
    tid = ((r, f, theta, sg(cm)[:, None],
            *_tidal_pre(b / a if k is None else ci, theta)) if tidal else None)
    sth, cth = sincos(theta)
    lo, hi = cA[0], cA[3]
    pad = 0.02 * (hi - lo) + 1e-9
    lo, hi = lo - pad, hi + pad
    tol = _KINK_TOL[dt] * (hi - lo)
    geo = (a, b, ecc, r, f, cth, sth, dt, tid)
    ph = lo + (hi - lo) * mx.array(np.linspace(0.0, 1.0, _N_SAMPLE), dtype=dt)
    ph = _add_extrema(_refine_grid(ph, geo, dt), geo, dt)
    S = ph.shape[-1]
    cnt = _count(ph, *geo)[0]
    change = cnt[:, 1:] != cnt[:, :-1]
    key = mx.sort(mx.where(change, mx.arange(S - 1), S), axis=-1)[:, :_N_EVENTS]
    ok = key < S
    j = mx.minimum(key, S - 2)
    plo = mx.take_along_axis(ph[:, :-1], j, axis=-1)
    phi = mx.take_along_axis(ph[:, 1:], j, axis=-1)
    clo = mx.take_along_axis(cnt[:, :-1], j, axis=-1)
    chi = mx.take_along_axis(cnt[:, 1:], j, axis=-1)

    def ex(v):
        return v[..., None]
    a3, b3, r3, f3, c3, s3 = (ex(v) for v in (a, b, r, f, cth, sth))
    ecc3 = None if ecc is None else (ex(ecc[0]), tuple(ex(c) for c in ecc[1]))
    tid3 = None if tid is None else tuple(ex(v) for v in tid)
    geo3 = (a3, b3, ecc3, r3, f3, c3, s3, dt, tid3)
    tol3 = ex(tol)
    M_ = _N_SECT
    u = mx.array(np.linspace(0.0, 1.0, M_ + 1)[1:-1], dtype=dt)
    # each bracket's changes in turn, by _N_SECT-way sections (one count
    # over all of them per round, to the first change: bisection's answer)
    out = []
    pl0, cl = plo, clo
    for _ in range(_N_REP):
        live = ok & (cl != chi)
        pl, pr = pl0, phi
        for _ in range(_N_ROUNDS[dt]):
            pts = ex(pl) + ex(pr - pl) * u                        # (n, E, M - 1)
            same = _count(pts, *geo3)[0] == ex(cl)
            lead = mx.sum(mx.cumprod(same.astype(mx.int32), axis=-1), axis=-1)
            g = mx.concatenate([ex(pl), pts, ex(pr)], axis=-1)    # (n, E, M + 1)
            pl = mx.take_along_axis(g, ex(lead), axis=-1)[..., 0]
            pr = mx.take_along_axis(g, ex(lead + 1), axis=-1)[..., 0]
        out.append(mx.where(live, 0.5 * (pl + pr), mx.inf))
        pl0 = mx.minimum(pr + tol, phi)
        cl = mx.where(live, _count(ex(pl0), *geo3)[0][..., 0], chi)
    kk = mx.sort(mx.concatenate(out, axis=-1), axis=-1)
    return sg(_merge_kinks(kk, tol))


def _merge_kinks(kk, tol):
    """(n, m) sorted kinks: those within tol of the one before dropped,
    the first _N_EVENTS kept."""
    gap = kk[:, 1:] - kk[:, :-1]
    dup = mx.concatenate([mx.zeros_like(kk[:, :1]) > 0, gap <= tol], axis=-1)
    return mx.sort(mx.where(dup, mx.inf, kk), axis=-1)[:, :_N_EVENTS]


def _tidal_domain(xp, rv, q, a=None, ci=None, e=None, mu=None, tol=1e-12,
                  large=False):
    """The locked planet's domain, as (ok, message) pairs; xp is numpy or
    mlx.core, and the optional arguments add their own conditions:

    * q in (-1/3, 1);
    * mu, the mass ratio (0: no offset), finite and not negative;
    * e, the eccentricity -- given at all, the eccentric path: q follows
      the separation on the cubic's branch through 0, so q itself must be
      on it, in _TIDAL_Q_RANGE, and the cubic's right side at periastron in
      _TIDAL_G_RANGE;
    * the ellipsoid's long axis squared within its short axis, at
      periastron: the oblate domain A^2 / B <= 1 at every phase (tol: the
      rounding allowed, the data's) -- unless ``large``: the four-crossing
      form of the columns, for a planet beyond it (_large_tidal);
    * ci, cos i, below 1: b within the orbit;
    * with mu and a, the offset below _TIDAL_OFFSET_MAX of the periastron
      distance."""
    out = [((q > -1.0 / 3.0) & (q < 1.0), "tidal_q must be in (-1/3, 1)")]
    if mu is not None:
        out.append(((mu >= 0.0) & (mu < math.inf),
                    "mass_ratio must be finite and not negative"))
    qs = xp.clip(q, -0.3, 0.99)            # finite outside; the first masks it
    ome = 1.0
    if e is not None:
        lo, hi = _TIDAL_G_RANGE
        qlo, qhi = _TIDAL_Q_RANGE
        out.append(((e >= 0.0) & (e < 1.0), "the eccentricity must be in [0, 1)"))
        ome = 1.0 - xp.clip(e, 0.0, 0.999)
        qc = xp.clip(q, qlo, qhi)
        gp = qc * (1.0 + 3.0 * qc) * (1.0 - qc) / ome ** 3
        out.append(((q > qlo) & (q < qhi),
                    "with an eccentricity given (even 0), tidal_q must be in "
                    f"({qlo:.4f}, {qhi:.4f}): the shape follows the "
                    "separation on that branch"))
        out.append(((gp > lo) & (gp < hi),
                    "the shape at periastron is out of range: q (1 + 3 q)"
                    f"(1 - q) / (1 - e)^3 must be in ({lo}, {hi})"))
        qs = _q_of_g(xp.clip(gp, lo, hi))
    r2 = rv * ((1.0 + 3.0 * qs) * (1.0 - qs)) ** (-1.0 / 3.0)
    if not large:
        out.append((_tidal_two_crossing(xp, rv, qs, tol),
                    "the ellipsoid's long axis squared exceeds its short "
                    "axis: the planet could cross the stellar limb more "
                    "than twice, and its light curve has kinks that four "
                    "contacts do not name"))
    if ci is not None:
        out.append((xp.abs(ci) < 1.0,
                    "the impact parameter is outside the orbit: cos i >= 1"))
    if mu is not None and a is not None:
        pos = mu > 0.0
        m1 = xp.where(pos, mu, 1.0)
        cm = xp.where(pos, 1.0 / (m1 * (1.0 + m1)), 0.0)
        # r2 along the orbit is at most the larger of rv and its periastron
        # value
        out.append((cm * (xp.maximum(rv, r2) / a) ** 5 < _TIDAL_OFFSET_MAX * ome,
                    "the centre's offset exceeds a tenth of the periastron "
                    "distance: mass_ratio is too small for this planet"))
    return out


def _tidal_two_crossing(xp, rv, qs, tol=1e-12):
    """Whether a locked planet of volumetric radius rv and (periastron)
    shape qs stays in the two-crossing domain at every phase: its long axis
    squared within its short axis, A^2 / B <= 1 for every outline."""
    u, v = 1.0 + 3.0 * qs, 1.0 - qs
    r2 = rv * (u * v) ** (-1.0 / 3.0)
    return r2 * xp.maximum(u, v) ** 2 <= xp.minimum(u, v) * (1.0 + tol)


def _large_tidal(rv, q, e=None, large_occultor=None):
    """oblate._large_outline for a locked planet: may an outline leave the
    two-crossing domain at some phase (_tidal_two_crossing, at periastron
    on an eccentric orbit)? Host values decide; arrays as there."""
    if any(isinstance(v, mx.array) for v in (rv, q, e)):
        if large_occultor is not None:
            return bool(large_occultor)
        from .hybrid import _LARGE
        return _LARGE.get() is True
    rv, q = np.asarray(rv, dtype=np.float64), np.asarray(q, dtype=np.float64)
    qs = np.clip(q, -0.3, 0.99)
    if e is not None:
        lo, hi = _TIDAL_G_RANGE
        qlo, qhi = _TIDAL_Q_RANGE
        ome = 1.0 - np.clip(np.asarray(e, dtype=np.float64), 0.0, 0.999)
        qc = np.clip(q, qlo, qhi)
        qs = _q_of_g(np.clip(qc * (1.0 + 3.0 * qc) * (1.0 - qc) / ome ** 3, lo, hi))
    with np.errstate(all="ignore"):
        return bool(not np.all(_tidal_two_crossing(np, rv, qs)))


def _check_tidal_domain(rv, q, a=None, ci=None, e=None, mass_ratio=None,
                        large=False):
    """``_tidal_domain`` for host values, raising; with an mx.array among
    them the graph checks instead (_in_tidal_domain: NaN outside), as
    _check_domain's."""
    vals = dict(rv=rv, q=q, a=a, ci=ci, e=e, mu=mass_ratio)
    if any(isinstance(v, mx.array) for v in vals.values()):
        return
    vals = {k: None if v is None else np.asarray(v, dtype=np.float64)
            for k, v in vals.items()}
    with np.errstate(all="ignore"):
        for ok, msg in _tidal_domain(np, **vals, large=large):
            if not np.all(ok):
                raise ValueError(msg)


def _check_tidal_orbit(a, b, rv, q, k=None, h=None, ew=False, ci=None,
                       mass_ratio=None, large=False):
    """_check_tidal_domain from the sampler API's (a, b, k, h): cos i as
    metal._ecc_shape's. True if it checked: host values need no mask, whose
    rounding, in the data's precision, could refuse what passed here."""
    vals = [a, b, rv, q, mass_ratio] + ([k, h] if k is not None else []) \
        + ([ci] if ci is not None else [])
    if any(isinstance(v, mx.array) for v in vals):
        return False
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    e = None
    with np.errstate(all="ignore"):
        if k is None:
            ci = b / a if ci is None else ci
        else:
            k, h = np.asarray(k, dtype=np.float64), np.asarray(h, dtype=np.float64)
            e = k if ew else k * k + h * h
            esw = e * np.sin(h) if ew else h * np.sqrt(e)
            if ci is None:
                ci = b * (1.0 + esw) / (a * np.maximum(1.0 - e * e,
                                                       1.0 - M._E_MAX ** 2))
    _check_tidal_domain(rv, q, a, ci, e, mass_ratio, large)
    return True


def _in_tidal_domain(rv, q, e=None, a=None, ci=None, mu=None, large=False):
    """``_tidal_domain`` as one mask, for array arguments."""
    tol = 1e-12 if rv.dtype == mx.float64 else 1e-6
    ok = None
    for m, _ in _tidal_domain(mx, rv, q, a, ci, e, mu, tol, large):
        ok = m if ok is None else ok & m
    return ok


# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------

def _split_count(kinks, period, exp_time, most):
    """The contact rule's split points per exposure for these kinks ((n,
    E) phase offsets, +inf in unused slots): the most of them any one
    window of exp_time can hold, at least _K_SPLIT and at most ``most``.
    An exposure that held more than it splits at would leave a kink inside
    a piece, which then converges only slowly in n_gl (a nearly edge-on
    ring's crowd of kinks: 5e-5 at n_gl = 5). It reads the kinks on the
    host, so only an eager caller may ask (rings_tau's graph, which is
    never compiled): under mx.compile that read is not an exception but a
    broken interpreter, and the oblate graph, which TransitModel compiles,
    takes _K_LARGE instead."""
    kn = np.array(mx.stop_gradient(kinks), dtype=np.float64)
    per = np.array(mx.stop_gradient(period), dtype=np.float64)
    te = np.sort(kn * (np.reshape(per, (-1, 1)) if per.ndim else per) / _TWO_PI, axis=-1)
    fin = np.isfinite(te)
    te = np.where(fin, te, 0.0)
    best = 0
    for j in range(te.shape[-1]):
        c = np.sum(fin & fin[:, j:j + 1] & (te >= te[:, j:j + 1])
                   & (te - te[:, j:j + 1] < exp_time), axis=-1)
        best = max(best, int(np.max(c, initial=0)))
    return int(min(max(best, _K_SPLIT), most))


def _exposure_nodes_kinks(t, period, exp_time, kinks, n_gl, dtype, k_split=_K_SPLIT):
    """Nodes and weights over each exposure window [t - e/2, t + e/2],
    split at the kinks inside it (the earliest ``k_split``: _split_count's,
    as many as one exposure holds). t: (n, ...) times since mid-transit;
    kinks: (n, E) phase offsets. Returns (times, weights) with a trailing
    axis of (k_split + 1) * n_gl, weights summing to 1."""
    from .exposure import gauss_legendre
    xg, wg = gauss_legendre(n_gl)
    xg, wg = mx.array(xg, dtype=dtype), mx.array(wg, dtype=dtype)
    half = 0.5 * exp_time
    t1, t2 = t - half, t + half
    tc = mx.round(t / period) * period                    # the epoch's centre
    extra = (1,) * (t.ndim - 1)
    kn = mx.reshape(kinks, (kinks.shape[0],) + extra + (kinks.shape[-1],))
    per = mx.reshape(period, (-1,) + extra + (1,)) if period.ndim else period
    te = tc[..., None] + kn * (per / _TWO_PI)
    inside = (te > t1[..., None]) & (te < t2[..., None])
    key = mx.sort(mx.where(inside, te, mx.inf), axis=-1)[..., :k_split]
    edges = [t1] + [mx.where(mx.isinf(key[..., j]), t2, key[..., j])
                    if j < key.shape[-1] else t2 for j in range(k_split)] + [t2]
    for i in range(1, len(edges)):
        edges[i] = mx.maximum(edges[i], edges[i - 1])
    times, weights = [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mid, hw = 0.5 * (lo + hi), 0.5 * (hi - lo)
        times.append(mid[..., None] + hw[..., None] * xg)
        weights.append(hw[..., None] * wg / exp_time)
    W = mx.concatenate(weights, axis=-1)
    W = W / mx.sum(W, axis=-1, keepdims=True)
    return mx.concatenate(times, axis=-1), W


def _orbit_consts(a, b, k, h, ew=False):
    """(cos i, anchored constants) of the transit-anchored orbit, from b
    at conjunction and (k, h) = sqrt(e) (cos w, sin w) -- or, with ``ew``,
    from (k, h) holding (e, w [rad]) themselves (anchor_constants_ew):
    exact in d/de at e = 0, where the (k, h) map is singular (TransitModel's
    array-ecc route). cos i is metal._ecc_shape's, written in (e, e sin w)."""
    from .anchored import anchor_constants, anchor_constants_ew, cos_inc_from_b
    if not ew:
        return M._ecc_shape(a, b, k, h)[2], anchor_constants(k, h)
    e, w = k, h
    esw = e * sincos(w)[0]
    ci = cos_inc_from_b(a, b, e, esw, M._E_MAX)
    return ci, anchor_constants_ew(e, w)


def _contact_kh(k, h, ew):
    """(k, h) for the detached contact starts; on the (e, w) route,
    sqrt(e) (cos w, sin w) -- the contacts carry no gradient."""
    if not ew:
        return k, h
    s, c = sincos(h)
    sq = mx.sqrt(mx.maximum(k, 0.0))
    return mx.stop_gradient(sq * c), mx.stop_gradient(sq * s)


def _tau_graph(tau, period, a, b, r, f, theta, w2d, exp_time, mode, n_gl,
               n_sub, law, basis=False, k=None, h=None, ew=False,
               contacts=None, tidal=False, cm=None, large=False, k_split=None):
    """The oblate counterpart of ``metal_hybrid._tau_graph``: the same
    exposure rules, contacts detached and the period detached in the node
    map exactly as there. ``contacts``: the contact rule's (n, 4)
    (_graph_contacts), computed here if not given. ``tidal``: (r, f, theta)
    hold (rv, q, tw), each node having its own outline; cm is the offset's
    coefficient, read on an eccentric orbit ((a, b) hold a circular one's).
    ``large``: the outline may leave the two-crossing domain -- the columns'
    general form, a far-side point clear of it, and ``contacts`` the
    (n, _N_EVENTS) kinks (_graph_kinks) in place of the four contacts."""
    from .exposure import exposure_nodes
    law = get_law(law)
    ecc = k is not None
    pars = (period, a, b, r, f, theta) + ((k, h) if ecc else ())
    cm_col = None if cm is None else (lambda nk: mx.reshape(cm, (-1,) + (1,) * nk))

    def col(nk):
        return [mx.reshape(p, (-1,) + (1,) * nk) for p in pars]

    def orbit(cols):
        per, av, bv = cols[:3]
        if not ecc:
            return per, av, bv, None
        kv, hv = cols[-2:]
        return per, av, bv, _orbit_consts(av, bv, kv, hv, ew)

    def inst(tt, nk):
        cols = col(nk)
        per, av, bv, eo = orbit(cols)
        rv, fv, thv = cols[3:6]
        phi = (_TWO_PI / per) * tt
        if tidal:
            X, Y, _, _, front, rv, fv, thv = _tidal_instant(
                phi, av, bv, eo, rv, fv, thv, cm_col(nk))
        else:
            X, Y, _, _, front = _sky(phi, av, bv, eo)
        far = (2.0 + 2.0 * mx.stop_gradient(rv / mx.sqrt(1.0 - fv)) if large
               else _FAR)
        X = mx.where(front, X, far)
        Y = mx.where(front, Y, 0.0)
        sth, cth = sincos(thv)
        x0, y0 = X * cth + Y * sth, -X * sth + Y * cth
        if large:
            return shape_cols_oblate(x0, y0, rv, fv, law, large_occultor=True)
        return shape_cols_oblate(x0, y0, rv, fv, law)

    if mode == M._INT_NONE or exp_time == 0.0:
        Bc = inst(tau, 1)
    elif mode == M._INT_SUPER:
        half = 0.5 * exp_time
        off = (np.linspace(-half, half, int(n_sub)) if n_sub > 1
               else np.zeros(1))
        nodes = tau[..., None] + mx.array(off, dtype=tau.dtype)
        Bc = mx.mean(inst(nodes, 2), axis=-2)
    else:
        per1 = col(1)[0]
        if contacts is None:
            contacts = (_graph_kinks if large else _graph_contacts)(
                a, b, r, f, theta, k, h, ew, tidal, cm)
        if large:
            if k_split is None:
                k_split = _K_LARGE
            T, W = _exposure_nodes_kinks(tau, mx.stop_gradient(per1), exp_time,
                                         contacts, int(n_gl), tau.dtype, k_split)
        else:
            cs = tuple(contacts[:, j:j + 1] for j in range(4))
            T, W = exposure_nodes(tau, tau * 0.0, mx.stop_gradient(per1),
                                  exp_time, cs, int(n_gl), dtype=tau.dtype)
        Bc = mx.sum(inst(T, 2) * W[..., None], axis=-2)
    if basis:
        return Bc
    return combine_cols(Bc, w2d, law)


def _graph_contacts(a, b, r, f, theta, k=None, h=None, ew=False,
                    tidal=False, cm=None):
    """The contact rule's (n, 4) contact phases for _tau_graph's canonical
    (n,) inputs, detached."""
    if k is None:
        cs = _contact_offsets_oblate(a, b, r, f, theta, tidal=tidal, cm=cm)
    else:
        ci, consts = _orbit_consts(a, b, k, h, ew)
        kc, hc = _contact_kh(k, h, ew)
        cs = _contact_offsets_oblate(a, b, r, f, theta, kc, hc, ci,
                                     consts=consts, tidal=tidal, cm=cm)
    return mx.stack([mx.reshape(c, (-1,)) for c in cs], axis=1)


def _graph_kinks(a, b, r, f, theta, k=None, h=None, ew=False, tidal=False,
                 cm=None):
    """_graph_contacts for an outline beyond the two-crossing domain: the
    (n, _N_EVENTS) kinks (_large_kinks), detached."""
    if k is None:
        return _large_kinks(a, b, r, f, theta, tidal=tidal, cm=cm)
    ci, consts = _orbit_consts(a, b, k, h, ew)
    kc, hc = _contact_kh(k, h, ew)
    return _large_kinks(a, b, r, f, theta, kc, hc, ci, consts=consts,
                        tidal=tidal, cm=cm)


# Evaluation points (sets x times x exposure nodes) per block of the fp64
# graph (_in_blocks): ~1-3 KB of intermediates each, so ~0.3-0.8 GB.
_OBLATE_BLOCK = 1 << 18
# The general form beyond the two-crossing domain holds ~7 KB per point
# (its four arcs and four limb arcs), so a quarter of that: ~0.4 GB.
_LARGE_BLOCK = 1 << 16


def _nodes_per_time(exp_time, mode, n_gl, n_sub, k_split=_K_SPLIT):
    """Points the graph evaluates per time (``_tau_graph``'s exposure rule:
    the contact rule's k_split + 1 pieces of n_gl nodes)."""
    if mode == M._INT_NONE or exp_time == 0.0:
        return 1
    if mode == M._INT_SUPER:
        return max(int(n_sub), 1)
    return (int(k_split) + 1) * int(n_gl)


_block_fns: dict = {}


def _block_fn(exp_time, mode, n_gl, n_sub, law, basis, ew, present,
              compiled, tidal=False, large=False, k_split=None):
    """``run(tt, rows)`` for _in_blocks: _tau_graph on one block's rows
    (``present``: which of them are arrays). ``compiled``: under
    mx.compile, cached per configuration -- every block has one shape, so
    one trace serves them all, where compiling a whole blocked call traces
    every block (minutes at 30 blocks)."""
    def raw(tt, *arrs):
        it = iter(arrs)
        *p6, w, kk, hh, c, cm = [next(it) if p else None for p in present]
        return _tau_graph(tt, *p6, w, exp_time, mode, n_gl, n_sub, law,
                          basis=basis, k=kk, h=hh, ew=ew, contacts=c,
                          tidal=tidal, cm=cm, large=large, k_split=k_split)
    fn = raw
    if compiled:
        key = (float(exp_time), int(mode), int(n_gl), int(n_sub), law,
               bool(basis), bool(ew), present, bool(tidal), bool(large), k_split)
        fn = _block_fns.get(key)
        if fn is None:
            fn = _block_fns[key] = mx.compile(raw)
    return lambda tt, rows: fn(tt, *[x for x in rows if x is not None])


def _pad(x, size, axis):
    """``x`` padded to ``size`` along ``axis`` (0 or 1) with its last slice."""
    k = size - x.shape[axis]
    if k == 0:
        return x
    last = x[-1:] if axis == 0 else x[:, -1:]
    shape = list(x.shape)
    shape[axis] = k
    return mx.concatenate([x, mx.broadcast_to(last, shape)], axis=axis)


def _in_blocks(run, tau2d, rows, nodes, block, per_time=None):
    """``run(tau2d, rows)`` -- the oblate or ringed graph, (n, m[, ncol]) --
    in blocks of at most ``block`` evaluation points, concatenated lazily.
    The graphs hold their fp64 intermediates until evaluated (~1-3 KB per
    point oblate, ~20-24 KB ringed: ~24 GB at 10^6 ringed points); MLX
    evaluates the blocks one after another and frees each block's
    intermediates before the next, so the peak is one block's, at no cost
    in time. Each flux depends only on its own row (``rows``: the per-set
    (n, ...) arrays, or None) and time. Blocks are whole rows
    while a row fits, else one row's times; equal-sized, padded with the
    last row or time and the padding dropped, so one compiled shape and one
    cached buffer set serve every block (a shorter last block would
    allocate, and cache, a second set). ``per_time``: (n, m, ...) arrays
    sliced and padded with tau2d, passed on as ``run(tt, rows, *per_time)``."""
    n, m = tau2d.shape
    per_row = nodes * m
    pts = list(per_time or ())

    def call(tt, rws, pt):
        return run(tt, rws, *pt) if per_time is not None else run(tt, rws)
    if n * per_row <= block:
        return call(tau2d, rows, pts)

    def equal(total, most):
        nb = -(-total // max(most, 1))
        return nb, -(-total // nb)

    def sl(x, i, j):
        return None if x is None else x[i:j]
    if per_row <= block:
        nb, size = equal(n, block // per_row)
        tp = _pad(tau2d, nb * size, 0)
        rp = [None if x is None else _pad(x, nb * size, 0) for x in rows]
        pp = [_pad(x, nb * size, 0) for x in pts]
        return mx.concatenate(
            [call(tp[i * size:(i + 1) * size],
                  [sl(x, i * size, (i + 1) * size) for x in rp],
                  [x[i * size:(i + 1) * size] for x in pp])
             for i in range(nb)], axis=0)[:n]
    nb, size = equal(m, block // nodes)
    tp = _pad(tau2d, nb * size, 1)
    pp = [_pad(x, nb * size, 1) for x in pts]
    return mx.concatenate(
        [mx.concatenate([call(tp[j:j + 1, i * size:(i + 1) * size],
                              [sl(x, j, j + 1) for x in rows],
                              [x[j:j + 1, i * size:(i + 1) * size] for x in pp])
                         for i in range(nb)], axis=1)
         for j in range(n)], axis=0)[:, :m]


@fp64_on_cpu
def flux_dev_from_tau_oblate(tau, period, a, b, r, f, theta, law, u,
                             exp_time, mode, n_gl, n_sub, basis=False,
                             k=None, h=None, ew=False, use_metal=True,
                             compile_blocks=False, tidal=False,
                             mass_ratio=None, large_occultor=None):
    """``metal.flux_dev_from_tau`` with ``f=`` (that function validates the
    keywords and delegates here). fp32 data on the GPU stream takes the
    oblate Metal kernels (``metal_oblate``) unless ``use_metal`` is False;
    anything else runs this graph, fp64 on the CPU stream, in blocks of at
    most _OBLATE_BLOCK points (_in_blocks) -- each block compiled once for
    all (they share one shape) with ``compile_blocks``, TransitModel's
    route for a call too large to compile whole. ``ew``: (k, h) hold (e, w
    [rad]) -- TransitModel's array-ecc route (_orbit_consts). ``tidal``:
    (r, f, theta) hold (rv, q, tw), a tidally locked planet, with its
    ``mass_ratio`` (None: no offset). ``large_occultor``: whether the
    outline may leave the two-crossing domain (oblate._large_outline,
    _large_tidal), for array values; host values decide for themselves.
    The Metal kernels take its general form too (metal_oblate, large)."""
    from .metal_hybrid import _canon_w
    law = get_law(law)
    if tau.ndim not in (1, 2):
        raise ValueError(f"tau must be (m,) or (n, m); got {tau.shape}")
    checked = False
    if tidal:
        e_host = None
        if k is not None and not any(isinstance(v, mx.array) for v in (k, h)):
            kk, hh = np.asarray(k, np.float64), np.asarray(h, np.float64)
            e_host = kk if ew else kk * kk + hh * hh
        elif k is not None:
            e_host = mx.array(0.0)          # an array: the declaration decides
        large = _large_tidal(r, f, e_host, large_occultor)
        checked = _check_tidal_orbit(a, b, r, f, k, h, ew, mass_ratio=mass_ratio,
                                     large=large)
    else:
        large = _large_outline(r, f, large_occultor)
        _check_domain(0.0 if large else r, f)
    squeeze = tau.ndim == 1
    tau2d = tau[None, :] if squeeze else tau
    ecc = k is not None
    params = (period, a, b, r, f, theta) + ((k, h) if ecc else ())
    n_param = max((p.shape[0] if isinstance(p, mx.array) and p.ndim >= 1
                   else 1) for p in params)
    if not basis and isinstance(u, mx.array) and u.ndim == 2:
        n_param = max(n_param, u.shape[0])
    if isinstance(mass_ratio, mx.array) and mass_ratio.ndim >= 1:
        n_param = max(n_param, mass_ratio.shape[0])
    n = max(tau2d.shape[0], n_param)
    pc = [M._canon_param(p, n, tau2d.dtype) for p in params]
    if tau2d.shape[0] != n:
        tau2d = mx.broadcast_to(tau2d, (n, tau2d.shape[1]))
    kh = pc[-2:] if ecc else [None, None]
    cm = dom = None
    if tidal:
        mu = M._canon_param(0.0 if mass_ratio is None else mass_ratio,
                            n, tau2d.dtype)
        cm = _tidal_cm(mu)
        if ecc:
            e_d = kh[0] if ew else kh[0] * kh[0] + kh[1] * kh[1]
            ci_d = _orbit_consts(pc[1], pc[2], kh[0], kh[1], ew)[0]
        else:
            e_d, ci_d = None, pc[2] / pc[1]
        dom = (mx.ones((n,), dtype=mx.bool_) if checked else
               mx.stop_gradient(_in_tidal_domain(pc[3], pc[4], e_d, pc[1],
                                                 ci_d, mu, large)))
        if not ecc:
            pc[1], pc[2] = _tidal_offset(pc[1], pc[2], pc[3], pc[4], cm)
    w2d = (None if basis else
           _canon_w(u, n, law.n_w, tau2d.dtype, law.name))
    if (use_metal and tau2d.dtype == mx.float32 and M._gpu_stream_active()
            and M.metal_available()):
        from .metal_oblate import flux_dev_from_tau_oblate_kernel
        from .oblate import _in_domain
        out = flux_dev_from_tau_oblate_kernel(
            tau2d, *pc[:6], w2d, exp_time, mode, n_gl, n_sub, law,
            basis=basis, k=kh[0], h=kh[1], ew=ew, tidal=tidal, cm=cm,
            large=large)
        ok = (dom if tidal else (((pc[4] >= 0.0) & (pc[4] < 1.0)) if large
                                 else _in_domain(pc[3], pc[4])))[:, None]
        out = mx.where(ok[..., None] if basis else ok, out, mx.nan)
    else:
        # the contact rule's contacts depend on the parameters alone: once
        # per set, not per block
        contact = mode not in (M._INT_NONE, M._INT_SUPER) and exp_time != 0.0
        cs = ((_graph_kinks if large else _graph_contacts)(
            *pc[1:6], kh[0], kh[1], ew, tidal, cm) if contact else None)
        ks = _K_LARGE if contact and large else _K_SPLIT

        rows = [*pc[:6], w2d, *kh, cs, cm]
        run = _block_fn(exp_time, mode, n_gl, n_sub, law, basis, ew,
                        tuple(x is not None for x in rows), compile_blocks,
                        tidal, large, ks)
        out = _in_blocks(run, tau2d, rows,
                         _nodes_per_time(exp_time, mode, n_gl, n_sub, ks),
                         _LARGE_BLOCK if large else _OBLATE_BLOCK)
        if tidal:
            ok = dom[:, None]
            out = mx.where(ok[..., None] if basis else ok, out, mx.nan)
    return out[0] if squeeze and n == 1 else out


# --------------------------------------------------------------------------
# secondary eclipses
# --------------------------------------------------------------------------

# no shapes and no poles: the shape basis is the uniform column E0 alone
_AREA = HybridLaw("area", (), ())


def _eclipse_graph(tau, period, a, b, r, f, theta, k=None, h=None, ew=False,
                   large=False):
    """The visible fraction of a uniform oblate planet's disc, minus 1, on
    (n, m) tau and (n,) parameters. The planet is behind the star, so the
    near side of the orbit takes the far-side stand-in and the far side is
    live. E0 is minus the area of the planet's outline inside the star's
    disc, so the fraction is 1 + E0 / (pi r^2) (r is the area-equivalent
    radius), the spherical path's rule; r = 0 is a point planet, always
    visible. theta is the sky angle at transit: the outline's projection
    is the same all along the orbit. ``large``: the outline may leave the
    two-crossing domain (shape_cols_oblate's general form)."""
    per, av, bv, rv, fv, thv = (mx.reshape(p, (-1, 1))
                                for p in (period, a, b, r, f, theta))
    eo = None
    if k is not None:
        eo = _orbit_consts(av, bv, mx.reshape(k, (-1, 1)),
                           mx.reshape(h, (-1, 1)), ew)
    X, Y, _, _, front = _sky((_TWO_PI / per) * tau, av, bv, eo)
    far = 2.0 + 2.0 * mx.stop_gradient(rv / mx.sqrt(1.0 - fv)) if large else _FAR
    X = mx.where(front, far, X)
    Y = mx.where(front, 0.0, Y)
    sth, cth = sincos(thv)
    x0, y0 = X * cth + Y * sth, -X * sth + Y * cth
    if large:
        e0 = shape_cols_oblate(x0, y0, rv, fv, _AREA, large_occultor=True)[..., 0]
    else:
        e0 = shape_cols_oblate(x0, y0, rv, fv, _AREA)[..., 0]
    pos = rv > 0.0
    return mx.where(pos, e0 / mx.where(pos, math.pi * rv * rv, 1.0), 0.0)


def _eclipse_turned(a, b, k, h, ew=False):
    """An eccentric eclipse as the transit of the orbit turned by pi, (e, w
    + pi): (dev, cos i, the turned orbit's anchored constants, its impact
    parameter b_occ at occultation, its (k, h) for the detached contact
    starts). dev is occultation_offset - 1/2, mid-eclipse P (1/2 + dev)
    after mid-transit; with ``ew``, (k, h) hold (e, w [rad]) and dev comes
    from e cos w, smooth at e = 0."""
    from .anchored import anchor_constants, anchor_constants_ew
    from .eclipse import _occultation_offset_dev_ew, occultation_offset_dev
    from .exposure import contact_geometry
    ci = _orbit_consts(a, b, k, h, ew)[0]
    if ew:
        e, w = k, h
        turned = anchor_constants_ew(e, w + math.pi)
        dev = _occultation_offset_dev_ew(e, w)
        kc, hc = _contact_kh(e, w + math.pi, True)
    else:
        e = k * k + h * h
        turned = anchor_constants(-k, -h)
        dev = occultation_offset_dev(k, h)
        kc, hc = -k, -h
    b_occ = contact_geometry(a, e, turned[2], ci)[1]
    return dev, ci, turned, b_occ, kc, hc


def _eclipse_contacts(period, a, b, r, f, theta, k=None, h=None, ew=False,
                      large=False):
    """The contact rule's split of an eclipse for the graph: dev (n,),
    mid-eclipse P (1/2 + dev) after mid-transit, and the turned transit's
    four contact phases about it (n, 4) -- or with ``large`` its
    (n, _N_EVENTS) kinks (_large_kinks) -- detached (interior split
    points). The overlap of the turned transit is the eclipse's reflected
    through the star's centre, so the two share their kinks."""
    if k is None:
        dev = mx.zeros_like(period)
        if large:
            return dev, _large_kinks(a, b, r, f, theta)
        cs = _contact_offsets_oblate(a, b, r, f, theta)
    else:
        dev, ci, turned, b_occ, kc, hc = _eclipse_turned(a, b, k, h, ew)
        if large:
            return dev, _large_kinks(a, b_occ, r, f, theta, kc, hc, ci,
                                     consts=turned)
        cs = _contact_offsets_oblate(a, b_occ, r, f, theta, kc, hc, ci,
                                     consts=turned)
    cs = mx.stack([mx.reshape(c, (-1,)) for c in cs], axis=1)
    return dev, mx.stop_gradient(cs)


def _eclipse_graph_contact(tau, rows, dev, cs, ew, exp_time, n_gl,
                           large=False, k_split=_K_SPLIT):
    """_eclipse_graph averaged over each exposure by the contact rule:
    Gauss-Legendre on the window split at the contacts, which are held
    about mid-eclipse (_eclipse_contacts) and move with it, as the kernel's
    (metal_oblate's contact eclipse kernels), so the two routes' gradients
    are one quadrature's."""
    from .exposure import exposure_nodes
    n, m = tau.shape
    per = mx.reshape(rows[0], (-1, 1))
    # the time since each point's own mid-eclipse, within half a period
    d = (tau - 0.5 * per) - per * mx.reshape(dev, (-1, 1))
    d = d - per * mx.round(d / per)
    if large:
        T, W = _exposure_nodes_kinks(d, mx.stop_gradient(per), exp_time, cs,
                                     int(n_gl), tau.dtype, k_split)
    else:
        T, W = exposure_nodes(d, 0.0, mx.stop_gradient(per), exp_time,
                              tuple(cs[:, j:j + 1] for j in range(4)), int(n_gl),
                              dtype=tau.dtype)
    T = T + (tau - d)[..., None]
    vis = _eclipse_graph(mx.reshape(T, (n, -1)), *rows, ew=ew, large=large)
    return mx.sum(mx.reshape(vis, T.shape) * W, axis=-1)


_eclipse_block_fns: dict = {}


def _eclipse_block_fn(ecc, ew, compiled, exp_time=0.0, n_gl=0, large=False,
                      k_split=_K_SPLIT):
    """``run(tt, rows)`` for _in_blocks, as _block_fn's. ``n_gl`` > 0: the
    contact rule, the rows ending in (dev, cs) (_eclipse_contacts)."""
    def raw(tt, *rows):
        if n_gl:
            return _eclipse_graph_contact(tt, rows[:-2], *rows[-2:], ew,
                                          exp_time, n_gl, large, k_split)
        return _eclipse_graph(tt, *rows[:6], *(rows[6:] if ecc else ()),
                              ew=ew, large=large)
    fn = raw
    if compiled:
        key = (bool(ecc), bool(ew), float(exp_time), int(n_gl), bool(large), int(k_split))
        fn = _eclipse_block_fns.get(key)
        if fn is None:
            fn = _eclipse_block_fns[key] = mx.compile(raw)
    return lambda tt, rows: fn(tt, *rows)


@fp64_on_cpu
def eclipse_dev_from_tau_oblate(tau, period, a, b, r, f, theta, k=None,
                                h=None, ew=False, compile_blocks=False,
                                use_metal=True, exp_time=0.0, mode=None,
                                n_gl=5, large_occultor=None):
    """A uniform oblate planet's secondary eclipse: the visible fraction of
    its disc minus 1 (0 out of eclipse, -1 in totality), so that the flux
    is 1 + fp (1 + this). ``tau`` is (n, m) or (m,), the time since each
    point's mid-*transit* within half a period of it, as
    flux_dev_from_tau_oblate's (the orbit places the eclipse: near
    +-period / 2 on a circular orbit); arguments as there. Instantaneous,
    or with ``mode`` metal._INT_CONTACT and ``exp_time`` the contact rule:
    ``n_gl`` Gauss-Legendre nodes per piece of each exposure split at the
    contacts of the transit of the orbit turned by pi (_eclipse_turned),
    which are the eclipse's (TransitModel supersamples on its own grid).
    fp32 data on the GPU stream takes the Metal kernels
    (``metal_oblate.eclipse_vis_oblate_kernel``, and
    ``eclipse_vis_oblate_contact_kernel`` for the contact rule) unless
    ``use_metal`` is False; anything else runs the graph, fp64 on the CPU
    stream in blocks of at most _OBLATE_BLOCK points, each compiled once
    with ``compile_blocks``. ``large_occultor``: as
    flux_dev_from_tau_oblate's (the kernels take its general form too)."""
    if tau.ndim not in (1, 2):
        raise ValueError(f"tau must be (m,) or (n, m); got {tau.shape}")
    large = _large_outline(r, f, large_occultor)
    _check_domain(0.0 if large else r, f)
    squeeze = tau.ndim == 1
    tau2d = tau[None, :] if squeeze else tau
    ecc = k is not None
    params = (period, a, b, r, f, theta) + ((k, h) if ecc else ())
    n_param = max((p.shape[0] if isinstance(p, mx.array) and p.ndim >= 1
                   else 1) for p in params)
    n = max(tau2d.shape[0], n_param)
    rows = [M._canon_param(p, n, tau2d.dtype) for p in params]
    if tau2d.shape[0] != n:
        tau2d = mx.broadcast_to(tau2d, (n, tau2d.shape[1]))
    contact = mode == M._INT_CONTACT and exp_time != 0.0
    if (use_metal and tau2d.dtype == mx.float32 and M._gpu_stream_active()
            and M.metal_available()):
        from .oblate import _in_domain
        if contact:
            from .metal_oblate import eclipse_vis_oblate_contact_kernel
            out = eclipse_vis_oblate_contact_kernel(
                tau2d, *rows, ew=ew, exp_time=exp_time, n_gl=int(n_gl),
                large=large)
        else:
            from .metal_oblate import eclipse_vis_oblate_kernel
            out = eclipse_vis_oblate_kernel(tau2d, *rows, ew=ew, large=large)
        ok = (((rows[4] >= 0.0) & (rows[4] < 1.0)) if large
              else _in_domain(rows[3], rows[4]))
        out = mx.where(ok[:, None], out, mx.nan)
    elif contact:
        # the split depends on the parameters alone: once per set
        split = _eclipse_contacts(*rows, ew=ew, large=large)
        ks = _K_LARGE if large else _K_SPLIT
        out = _in_blocks(_eclipse_block_fn(ecc, ew, compile_blocks, exp_time,
                                           int(n_gl), large, ks),
                         tau2d, rows + list(split), (ks + 1) * int(n_gl),
                         _LARGE_BLOCK if large else _OBLATE_BLOCK)
    else:
        out = _in_blocks(_eclipse_block_fn(ecc, ew, compile_blocks, large=large),
                         tau2d, rows, 1, _LARGE_BLOCK if large else _OBLATE_BLOCK)
    return out[0] if squeeze and n == 1 else out
