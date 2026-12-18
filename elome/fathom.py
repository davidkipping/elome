"""Fathom coordinates: a transit's depth, chord and duration as sampling
coordinates.

A transit fitted in (r, b, a) shows curved, banana-shaped posteriors: depth
trades against limb darkening and the impact parameter, and the duration
against b and the stellar density. Fathom coordinates sample what the light
curve measures most directly:

    log_depth = log X,      X = A(r, b) L(beta, q)
    zeta      = -log(-log beta)
    log_t14   = log T14     (first to fourth contact, days)

* ``A`` is the occulted area over pi R*^2 of a uniform star at mid-transit,
  A = F(g) [r / (1 + r w(g))]^2, with g = ((1 + r)^2 - b^2) / (4 r), F(g)
  the fraction of the planet's disc on the star (1 for g >= 1) and
  w = max(0, 1 - g)^2. For a non-grazing transit A = r^2.
* ``L = I(mu) / <I>`` is the limb darkening's factor: the intensity under
  the planet's centre over the disc's mean, at mu^2 = 1 - beta^2. X is
  then close to the mid-transit depth, so it decouples r from the limb
  darkening.
* ``beta`` places the chord: g = G(A) (1 - beta^2), G(A) = (1 + sqrt A)^2 /
  (4 sqrt A). For a non-grazing transit beta = b / (1 + r) exactly; in a
  grazing one it carries on smoothly to 1 at external tangency. ``zeta``
  is beta's Gumbel coordinate, beta = exp(-exp(-zeta)): b -> 0 is a light
  tail at zeta -> -inf, not a wall.
* T14 sets a, through the circular orbit's duration,
  sin(pi T14 / P)^2 = ((1 + r)^2 - b^2) / (a^2 - b^2).

Every transiting geometry with 0 < b < 1 + r, r < 1 and T14 < P/2 has one
fathom point. A non-transiting b > 1 + r has none, and b = 0 lies at zeta =
-inf.

The prior. Sampling (log_depth, zeta, log_t14) changes the density, and
``fathom_to_physical`` returns the correction:

    log_jac = log |det d(r, b, ln rho*) / d(log_depth, zeta, log_t14)|

at fixed period and q. The epoch, the period and the q pass through
unchanged, so it is the whole Jacobian. With it, any prior on the physical
parameters stays exact: log posterior = log L + log pi(r, b, ln rho*, ...)
+ log_jac. It refers to ln rho*, so a prior uniform in ln rho* needs nothing
more; for one uniform in a, add log(a / 3).

rho* is the star's mean density in kg m^-3 (the Sun's is 1410), from
Kepler's third law with the planet's mass neglected: rho* = 3 pi a^3 /
(G P^2).

Circular orbits only. The MLX map is differentiable and float32-safe (it
works in beta^2 and 1 - beta^2 throughout, with no cancelling difference),
and the same code, run on numpy, is the float64 reference.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

__all__ = ["fathom_to_physical", "physical_to_fathom", "log_rho_from_a",
           "a_from_log_rho", "FATHOM_NAMES"]

#: the three coordinates, in the order they replace (r, b, a)
FATHOM_NAMES = ("log_depth", "zeta", "log_t14")

_G = 6.67430e-11                     # m^3 kg^-1 s^-2 (CODATA 2018)
_DAY = 86400.0
#: ln rho* = _LOGK + 3 ln a - 2 ln P, rho* in kg m^-3 and P in days
_LOGK = math.log(3.0 * math.pi / (_G * _DAY ** 2))
_LOG2 = math.log(2.0)
_PI = math.pi
_TINY = 1e-30

# F(g) pi = alpha - sin(alpha) cos(alpha), alpha = 2 asin(sqrt g): below
# alpha = 0.3 the difference cancels, so the series
# sum_k (-1)^(k+1) 2^(2k) alpha^(2k+1) / (2k+1)!, to k = 8, which is exact
# to float64 rounding there
_SEG_ALPHA = 0.3
_SEG_C = tuple((-1.0) ** (k + 1) * 2.0 ** (2 * k) / math.factorial(2 * k + 1)
               for k in range(1, 9))


def log_rho_from_a(a, period):
    """ln rho* [kg m^-3] of a circular orbit: a = a / R*, period in days."""
    xp = mx if isinstance(a, mx.array) or isinstance(period, mx.array) else np
    return _LOGK + 3.0 * xp.log(a) - 2.0 * xp.log(period)


def a_from_log_rho(log_rho, period):
    """a / R* from ln rho* [kg m^-3] and the period in days."""
    xp = mx if isinstance(log_rho, mx.array) or isinstance(period, mx.array) else np
    return _exp(xp, (log_rho - _LOGK + 2.0 * xp.log(period)) / 3.0)


# ---------------------------------------------------------------------------
# geometry, written once for both array libraries
# ---------------------------------------------------------------------------

_LN2_HI = 6.93147180369123816490e-01     # fdlibm's two-part ln 2
_LN2_LO = 1.90821492927058770002e-10


def _exp(xp, x):
    """exp; MLX's float64 exp is only float32-accurate, so there it is
    2^k (expm1(r) + 1), r = x - k ln 2, |r| <= ln 2 / 2: exact to float64
    rounding, and differentiable (k is piecewise constant)."""
    if xp is not mx or x.dtype != mx.float64:
        return xp.exp(x)
    k = mx.round(x * (1.0 / math.log(2.0)))
    r = (x - k * _LN2_HI) - k * _LN2_LO
    return (mx.expm1(r) + 1.0) * mx.power(mx.array(2.0, dtype=mx.float64), k)


def _sincos(xp, x):
    """sin and cos; MLX's float64 sin and cos are only float32-accurate
    (``elome.trig``)."""
    if xp is mx:
        from .trig import sincos
        return sincos(x)
    return np.sin(x), np.cos(x)


def _seg_F(xp, g):
    """F(g): the fraction of the planet's disc on the star (1 for g >= 1)."""
    inside = g < 1.0
    gs = xp.where(inside, xp.maximum(g, _TINY), 0.5)
    al = 2.0 * xp.arcsin(xp.sqrt(gs))
    sq = al * al
    ser = _SEG_C[-1]
    for c in _SEG_C[-2::-1]:
        ser = c + sq * ser
    ser = ser * sq * al
    direct = al - 0.5 * _sincos(xp, 2.0 * al)[0]
    F = xp.where(al < _SEG_ALPHA, ser, direct) / _PI
    return xp.where(inside, F, 1.0 + 0.0 * g)


class _LimbFactor:
    """L(beta^2) = I(mu) / <I> at mu^2 = 1 - beta^2 for one law and its
    weights, built from the law's q. ``d`` below is beta^2 = 1 - mu^2: every
    shape vanishes at the centre (d = 0), so each is a multiple of d and
    nothing cancels near it."""

    def __init__(self, xp, limb_dark, q):
        self.xp = xp
        if limb_dark == "quadratic":
            if xp is mx:
                from .ld import q_to_u
                self.u1, self.u2 = q_to_u(q[..., 0], q[..., 1])
            else:
                from .ld import q_to_u_np
                self.u1, self.u2 = q_to_u_np(q[..., 0], q[..., 1])
            self.law = None
            return
        from .hybrid import get_law
        law = get_law(limb_dark)
        self.law = law
        self.w = _weights(xp, limb_dark, law, q)
        # each even shape a0 + a1 x + a2 x^2 (x = mu^2, a0 + a1 + a2 = 0) is
        # -(a1 + 2 a2) d + a2 d^2 in d = 1 - x
        self.even = [(-(a[1] + 2.0 * a[2]), a[2]) for a in law.shapes]
        self.poles = []
        for e in law.eps:
            p = 1.0 + e
            self.poles.append((e, p, 1.0 / (e ** -2 - p ** -2)))
        self.mix = None if law.mix is None else np.asarray(law.mix)
        self.norms = [float(n) / _PI for n in law.norms()[1:]]

    def __call__(self, d):
        xp = self.xp
        if self.law is None:
            mu = xp.sqrt(xp.maximum(1.0 - d, 0.0))
            one_m_mu = d / (1.0 + mu)
            I = 1.0 - self.u1 * one_m_mu - self.u2 * one_m_mu * one_m_mu
            L = I / (1.0 - self.u1 / 3.0 - self.u2 / 6.0)
            return xp.maximum(L, _TINY)
        T = [c1 * d + c2 * d * d for c1, c2 in self.even]
        for e, p, inv_n in self.poles:
            # Pi_eps = [(x + e)^-2 - p^-2] / N_eps, x = 1 - d
            pm = p - d
            T.append(inv_n * d * (2.0 * p - d) / (pm * pm * p * p))
        if self.mix is None:
            S = T
        else:
            S = [sum(float(m) * t for m, t in zip(row, T)) for row in self.mix]
        num = 1.0
        den = 1.0
        for j, s in enumerate(S):
            num = num - self.w[j] * s
            den = den - self.w[j] * self.norms[j]
        return xp.maximum(num / den, _TINY)


def _weights(xp, limb_dark, law, q):
    """The hybrid law's shape weights from its q (``elome.ld``'s priors)."""
    from . import ld
    if xp is mx:
        if law.is_hybrid2_type:
            w1, w2 = ld.hybrid2_from_q(q[..., 0], q[..., 1], law=law)
            return [w1, w2]
        if law.name == "hybrid4":
            w = ld.hybrid4_from_q(q)
        else:
            w = ld.simplex_from_q(q)
        return [w[..., j] for j in range(law.n_w)]
    if law.is_hybrid2_type:
        w1, w2 = ld.hybrid2_from_q_np(q[..., 0], q[..., 1], law=law)
        return [w1, w2]
    if law.name == "hybrid4":
        w = ld.hybrid4_from_q_np(q)
    else:
        w = ld.simplex_from_q_np(q)
    return [w[..., j] for j in range(law.n_w)]


def _to_physical(xp, log_depth, zeta, log_t14, period, limb):
    """(log_depth, zeta, log_t14, P) -> (r, b, a, ln rho*, log_jac, ok)."""
    ez = _exp(xp, -zeta)
    beta = _exp(xp, -ez)
    beta2 = beta * beta
    omb2 = -xp.expm1(-ez) * (1.0 + beta)             # 1 - beta^2
    lomb2 = xp.log(xp.maximum(omb2, _TINY))
    # |d ln g / d zeta| at fixed A: 2 beta^2 e^-zeta / (1 - beta^2)
    ldg = _LOG2 - 2.0 * ez - zeta - lomb2
    logA = log_depth - xp.log(limb(beta2))
    s = _exp(xp, 0.5 * logA)                           # sqrt A
    Gs = (1.0 + s) * (1.0 + s) / (4.0 * s)
    g = Gs * omb2
    thc = _PI * _exp(xp, log_t14) / period
    F = _seg_F(xp, g)
    sF = xp.sqrt(F)
    om = xp.maximum(1.0 - g, 0.0)
    w = om * om
    y = s / sF
    den = 1.0 - w * y
    ok = (den > 0.0) & (thc > 0.0) & (thc < 0.5 * _PI)
    den = xp.where(den > 0.0, den, 1.0)
    r = y / den
    ok = ok & (r < 1.0)
    # b^2 = (1 + r)^2 - 4 r g, without the cancellation: r = s (1 + delta)
    delta = 1.0 / (sF * den) - 1.0
    b2 = 4.0 * r * Gs * beta2 - delta * (1.0 - s * r)
    graz = g < 1.0
    b2s = xp.maximum(b2, _TINY)
    b = xp.where(graz, xp.sqrt(b2s), beta * (1.0 + r))
    # ln beta = -ez exactly, also where beta underflows
    ldb = xp.where(graz, ldg - 0.5 * xp.log(b2s), ldg + ez - xp.log1p(r))
    thc = xp.where(ok, thc, 0.1)
    st, ct = _sincos(xp, thc)
    a2 = b * b + 4.0 * r * g / (st * st)
    log_rho = _LOGK + 1.5 * xp.log(a2) - 2.0 * xp.log(period)
    ljt = xp.log(3.0 * thc * ct / st) - xp.log1p(b * b * st * st / (4.0 * r * g))
    log_jac = (xp.log(r) + xp.log1p(r * w) - _LOG2 + xp.log(2.0 * r * g)
               + ldb + ljt)
    return r, b, xp.sqrt(a2), log_rho, log_jac, ok


def _is_mx(*args) -> bool:
    return any(isinstance(x, mx.array) for x in args)


def _check_law(limb_dark, q):
    from .hybrid import find_law
    if limb_dark == "quadratic":
        n_q = 2
    else:
        law = find_law(limb_dark)
        if law is None:
            raise ValueError(f"unknown limb_dark {limb_dark!r}; expected "
                             "'quadratic' or a hybrid law")
        n_q = law.n_w
    if q.shape[-1] != n_q:
        raise ValueError(f"{limb_dark} takes {n_q} q values in q's last axis; "
                         f"got shape {tuple(q.shape)}")


def fathom_to_physical(log_depth, zeta, log_t14, period, q,
                       limb_dark: str = "quadratic"):
    """Fathom coordinates -> (r, b, a, log_rho, log_jac).

    Args:
        log_depth, zeta, log_t14: the coordinates (``elome.fathom``); T14
            in days.
        period: days.
        q: the law's q, in its last axis: Kipping's (q1, q2) for
            "quadratic", or a hybrid law's q (``elome.ld``), as
            ``make_transit_target`` samples them.
        limb_dark: "quadratic" or a hybrid law (a name or ``HybridLaw``).

    Returns r = Rp/R*, b, a = a/R*, log_rho = ln rho* [kg m^-3] and log_jac
    = log |det d(r, b, ln rho*) / d(log_depth, zeta, log_t14)|, broadcast
    together. Where a point has no geometry (T14 >= P/2, or a depth too
    large for any r < 1 at that chord), log_jac is -inf and the other
    outputs are finite placeholders.

    With any ``mx.array`` input the map is MLX (differentiable, in the
    inputs' dtype: float32 on the GPU, float64 on the CPU stream);
    otherwise it is numpy float64.
    """
    if _is_mx(log_depth, zeta, log_t14, period, q):
        # mx.array() of a float64 numpy array is float32: take the dtype
        # of the inputs that are already MLX
        dt = next(x.dtype for x in (log_depth, zeta, log_t14, period, q)
                  if isinstance(x, mx.array))
        log_depth, zeta, log_t14, period, q = (
            x if isinstance(x, mx.array) else mx.array(np.asarray(x, np.float64), dtype=dt)
            for x in (log_depth, zeta, log_t14, period, q))
        _check_law(limb_dark, q)
        limb = _LimbFactor(mx, limb_dark, q)
        r, b, a, lr, lj, ok = _to_physical(mx, log_depth, zeta, log_t14,
                                           period, limb)
        return r, b, a, lr, mx.where(ok & mx.isfinite(lj), lj, -mx.inf)
    args = [np.asarray(x, np.float64) for x in (log_depth, zeta, log_t14, period)]
    q = np.asarray(q, np.float64)
    _check_law(limb_dark, q)
    with np.errstate(all="ignore"):
        limb = _LimbFactor(np, limb_dark, q)
        r, b, a, lr, lj, ok = _to_physical(np, *args, limb)
        lj = np.where(ok & np.isfinite(lj), lj, -np.inf)
    return tuple(x[()] for x in (r, b, a, lr, lj))


def physical_to_fathom(r, b, period, q, a=None, log_rho=None,
                       limb_dark: str = "quadratic"):
    """(r, b, a or ln rho*, period, q) -> (log_depth, zeta, log_t14),
    numpy float64: the inverse of ``fathom_to_physical``, for starting
    points and for reading a point's coordinates.

    Give the orbit's size as ``a`` (a/R*) or ``log_rho`` (ln rho*,
    kg m^-3), not both. Needs 0 < b < 1 + r, 0 < r < 1 and a > 1 + r (a
    transit): b = 0 itself lies at zeta = -inf, so start a little away
    from it.
    """
    if (a is None) == (log_rho is None):
        raise ValueError("give the orbit's size as a= or log_rho=, not both")
    r, b, period = (np.asarray(x, np.float64) for x in (r, b, period))
    q = np.asarray(q, np.float64)
    _check_law(limb_dark, q)
    a = (a_from_log_rho(np.asarray(log_rho, np.float64), period)
         if a is None else np.asarray(a, np.float64))
    if np.any(~((r > 0.0) & (r < 1.0))):
        raise ValueError("fathom coordinates need 0 < r < 1")
    if np.any(~((b > 0.0) & (b < 1.0 + r))):
        raise ValueError("fathom coordinates need 0 < b < 1 + r: b = 0 lies "
                         "at zeta = -inf, and b >= 1 + r does not transit")
    if np.any(~(a > 1.0 + r)):
        raise ValueError("fathom coordinates need a > 1 + r")
    if np.any(~(period > 0.0)):
        raise ValueError("period must be positive")
    c14 = (1.0 + r - b) * (1.0 + r + b)
    g = c14 / (4.0 * r)
    thc = np.arcsin(np.sqrt(c14 / ((a - b) * (a + b))))
    om = np.maximum(1.0 - g, 0.0)
    logA = np.log(_seg_F(np, g)) + 2.0 * (np.log(r) - np.log1p(r * om * om))
    s = np.exp(0.5 * logA)
    GA = (1.0 + s) ** 2 / (4.0 * s)
    graz = g < 1.0
    # 1 - beta^2 and -ln beta, each without a cancelling difference
    omb2 = np.where(graz, g / GA, (1.0 + r - b) * (1.0 + r + b) / (1.0 + r) ** 2)
    m_lbeta = np.where(graz, -0.5 * np.log1p(-np.minimum(g / GA, 1.0)),
                       np.log1p(r) - np.log(b))
    beta2 = np.where(graz, 1.0 - omb2, (b / (1.0 + r)) ** 2)
    with np.errstate(all="ignore"):
        limb = _LimbFactor(np, limb_dark, q)
        log_depth = logA + np.log(limb(beta2))
        zeta = -np.log(m_lbeta)
    log_t14 = np.log(period * thc / _PI)
    return tuple(np.asarray(x)[()] for x in np.broadcast_arrays(
        log_depth, zeta, log_t14))
