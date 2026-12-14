"""batman-style frontend: TransitParams + TransitModel.

Mirrors the API and conventions of Kreidberg's ``batman`` package for
drop-in familiarity:

    import elome
    params = elome.TransitParams()
    params.t0 = 0.0            # time of inferior conjunction
    params.per = 1.0           # orbital period
    params.rp = 0.1            # planet radius [stellar radii]
    params.a = 15.0            # semi-major axis [stellar radii]
    params.inc = 87.0          # inclination [deg]
    params.ecc = 0.0           # eccentricity
    params.w = 90.0            # planet's argument of periastron [deg]
    params.u = [0.1, 0.3]      # limb-darkening coefficients
    params.limb_dark = "quadratic"

    m = elome.TransitModel(params, t)
    flux = m.light_curve(params)          # numpy array

Differences from batman, by design:

* the quadratic/linear/uniform models are evaluated with the analytic
  ALFM19 formulation (float64 accuracy ~1e-13; batman's quadratic path
  carries a ~2e-8 floor from its Hastings E/K approximations), and the
  whole computation is an MLX graph — differentiable and GPU-capable;
* supported limb_dark: "uniform", "linear", "quadratic", "polynomial"
  for I(mu)/I0 = 1 - sum_n u_n (1-mu)^n at ANY order (ALFM19's M_n
  recursion, elome/poly.py), and the hybrid laws "hybrid2",
  "hybrid4", "hybrid5" (even powers of mu plus double poles, elementary
  and more accurate than quadratic; elome/hybrid.py), whose ``u``
  holds the shape-basis weights w; batman's non-polynomial laws
  ("nonlinear", "squareroot", ...) are not covered by this formulation;
* no error-tolerance machinery (`max_err`, `fac`, `nthreads`): the model
  is closed-form, there is no integration error to budget.

For float32 GPU *sampling* with thousands of chains, use
``elome.anvil`` instead — absolute times of order 2.45e6 days
cannot survive float32, so this frontend computes in float64 on the CPU
by default (`dtype=mx.float32` opts into the GPU at your own risk for
well-conditioned times).
"""

from __future__ import annotations

import copy
import math

import mlx.core as mx
import numpy as np

from .flux import flux_dev
from .metal import _gpu_stream_active, flux_dev_metal, metal_available
from .metal_hybrid import flux_dev_metal_hybrid
from .anchored import anchor_constants_ew, separation_anchored
from .hybrid import LAWS as _HYBRID_LAWS, find_law as _hybrid_law
from .hybrid import flux_dev_hybrid, large_occultors
from .vjp import flux_dev_analytic
from .poly import flux_dev_poly
from .exposure import (contact_geometry, contact_offsets,
                       contact_offsets_anchored, exposure_nodes)
from .solution import sn_dev
from .trig import sincos

__all__ = ["TransitParams", "TransitModel"]

_BUILTIN_LD = ("uniform", "linear", "quadratic", "polynomial")
_TWO_PI_ = 2.0 * math.pi


def _supported_ld() -> tuple:
    return _BUILTIN_LD + tuple(_HYBRID_LAWS)


def _is_vector_law(law) -> bool:
    """Coefficients enter the graph as one vector (uvec), not (u1, u2):
    the polynomial law at any order, and the hybrid laws at their fixed
    count of shape weights."""
    return law == "polynomial" or _hybrid_law(law) is not None


_RING_FIELDS = ("ring_in", "ring_out", "ring_f", "ring_tau")


def _is_ringed(params) -> bool:
    """params.ring_in given = a ringed planet; the other ring fields
    without it are an error."""
    ringed = getattr(params, "ring_in", None) is not None
    if not ringed and any(getattr(params, k, None) is not None
                          for k in _RING_FIELDS[1:]):
        raise ValueError("params.ring_out / ring_f / ring_tau describe a ring; "
                         "set params.ring_in too (or leave them all None)")
    return ringed


_SPOT_FIELDS = ("prot", "istar", "lam", "spot_epoch")


def _is_spotted(params) -> bool:
    """params.spots given = a spotted star; the star's rotation fields
    without it are an error."""
    spotted = getattr(params, "spots", None) is not None
    if not spotted and any(getattr(params, k, None) is not None
                           for k in _SPOT_FIELDS + ("spot_u",)):
        raise ValueError("params.prot / istar / lam / spot_epoch / spot_u "
                         "describe a spotted star; set params.spots too (or "
                         "leave them all None)")
    return spotted


def _spot_shape(spots):
    """The shape of params.spots: (K, 4), or (n_sets, K, 4) for batches."""
    shape = tuple(spots.shape) if isinstance(spots, mx.array) else np.shape(spots)
    if len(shape) not in (2, 3) or shape[-1] != 4 or shape[-2] < 1:
        raise ValueError("params.spots must be (K, 4) -- longitude, latitude, "
                         "angular radius [degrees], contrast per spot -- or "
                         "(n_sets, K, 4) in light_curves; got shape "
                         f"{shape}")
    return shape


_MOON_FIELDS = ("moon_r", "moon_a", "moon_per", "moon_q", "moon_inc",
                "moon_node", "moon_phase", "moon_ecc", "moon_w")


def _is_mooned(params) -> bool:
    """params.moon_r given = a planet with a moon; the other moon fields
    without it are an error."""
    mooned = getattr(params, "moon_r", None) is not None
    if not mooned and any(getattr(params, k, None) is not None
                          for k in _MOON_FIELDS[1:]):
        raise ValueError("params.moon_a / moon_per / moon_q / moon_inc / "
                         "moon_node / moon_phase / moon_ecc / moon_w describe "
                         "a moon; set params.moon_r too (or leave them all "
                         "None)")
    return mooned


# a batched field left None: its value (fp, theta, a ringed planet's f: 0;
# ring_tau: an opaque ring; istar: equator-on; spot_epoch: t0 and moon_inc:
# inc, filled in by _stack_params; the other moon fields 0)
_BATCH_DEFAULTS = {"ring_tau": math.inf, "istar": 90.0}
_SET_FALLBACK = {"spot_epoch": "t0", "moon_inc": "inc"}


def _is_oblate(params) -> bool:
    """params.f given = an oblate planet. theta alone is an error unless
    the planet has a ring or is tidally locked (theta is the oblate
    planet's or the ring's sky angle, or the locked planet's twist); a
    TransitParams without the attributes has neither."""
    obl = getattr(params, "f", None) is not None
    if (not obl and getattr(params, "theta", None) is not None
            and not _is_ringed(params)
            and getattr(params, "tidal_q", None) is None):
        raise ValueError("params.theta is an oblate planet's, a ring's or a "
                         "tidally locked planet's; set params.f, "
                         "params.ring_in or params.tidal_q too (or leave "
                         "theta None)")
    return obl


def _is_tidal(params) -> bool:
    """params.tidal_q given = a tidally locked planet. mass_ratio alone is
    an error: it is the locked planet's."""
    tidal = getattr(params, "tidal_q", None) is not None
    if not tidal and getattr(params, "mass_ratio", None) is not None:
        raise ValueError("params.mass_ratio is a tidally locked planet's; "
                         "set params.tidal_q too (or leave mass_ratio None)")
    return tidal


class TransitParams:
    """Object to store the physical parameters of the transit
    (attribute-compatible with batman.TransitParams).

    Any field may be a Python number, a numpy value or an ``mx.array``
    scalar (differentiable through ``TransitModel.light_curve_mx``), or
    an array of one value per parameter set for ``light_curves``.

    Fields (times in the units of ``t``, usually days; lengths in
    stellar radii; angles in degrees):

    - ``t0``: time of inferior conjunction (mid-transit). ``per``:
      orbital period. ``rp``: planet radius. ``a``: semi-major axis.
      ``inc``: orbital inclination. ``ecc``: eccentricity (default 0).
      ``w``: the planet's argument of periastron (default 90).
    - ``limb_dark``: the law, "uniform", "linear", "quadratic",
      "polynomial", or a hybrid law ("hybrid2", "hybrid4", "hybrid5",
      or a ``HybridLaw``); ``u``: its coefficients or weights.
    - ``fp``: planet-to-star flux ratio, for secondary eclipses.
    - ``f``, ``theta``: an oblate planet's projected flattening
      1 - B/A (``rp`` is then the area-equivalent radius) and the sky
      angle of its long axis from the direction of motion.
    - ``tidal_q``, ``mass_ratio``: a tidally locked triaxial planet in
      place of ``f`` (``rp`` the volumetric radius), and optionally the
      planet-to-star mass ratio for its offset towards the star.
    - ``ring_in``, ``ring_out``, ``ring_f``, ``ring_tau``: a ring's inner
      and outer radii in units of ``rp``, its projected flattening, and
      its normal optical depth (None: opaque).
    - ``spots``: a (K, 4) array of longitude, latitude, angular radius
      and contrast per spot; ``prot``: the star's rotation period;
      ``istar``, ``lam``: its spin inclination (None: 90) and
      sky-projected obliquity (None: 0); ``spot_epoch``: when the
      longitudes are measured (None: ``t0``).
    - ``moon_r``, ``moon_a``: a moon's radius and the planet-moon
      semi-major axis, in units of ``rp``; ``moon_per``: its period;
      ``moon_q``: its mass over the planet's (None: 0); ``moon_inc``,
      ``moon_node``: its orbit's inclination (None: ``inc``) and node
      (None: 0) on the sky, so the defaults are coplanar with the
      planet; ``moon_phase``: its mean argument of latitude at ``t0``
      less 90 (None: 0, the moon at conjunction, in front of the
      planet); ``moon_ecc``, ``moon_w`` (None: 0). ``t0``, ``per``,
      ``a``, ``inc``, ``ecc`` and ``w`` are then the barycentre's.
    - ``t_secondary`` (unused: the eclipse time follows from the orbit)
      and ``spot_u`` (reserved) exist for compatibility.

    Unset shape, ring, spot and moon fields (None) mean a spherical
    planet without a moon, on an unspotted star.
    """

    def __init__(self):
        self.t0 = None            # time of inferior conjunction
        self.per = None           # orbital period
        self.rp = None            # planet radius [stellar radii]
        self.a = None             # semi-major axis [stellar radii]
        self.inc = None           # orbital inclination [degrees]
        self.ecc = 0.0            # eccentricity
        self.w = 90.0             # planet's argument of periastron [degrees]
        self.u = []               # limb-darkening coefficients
        self.limb_dark = None     # "uniform" | "linear" | "quadratic"
        self.fp = None            # planet/star flux ratio (secondary)
        self.t_secondary = None   # unused; secondary timing is computed
        # an oblate planet (hybrid laws only; elome.oblate): projected
        # flattening f = 1 - B/A, with rp then the area-equivalent radius
        # sqrt(A B), and theta the sky angle of the long axis from the
        # direction of motion at transit [degrees]. None = spherical.
        self.f = None
        self.theta = None
        # a tidally locked triaxial planet (hybrid laws, primary transits),
        # in place of f: axes r1 = r2 (1 + 3 q) pointing at the star at
        # every instant, r2 along the orbit, r3 = r2 (1 - q) along its
        # normal, with rp then the volumetric radius (r1 r2 r3)^(1/3). The
        # outline changes through the transit; theta turns (r2, r3) about
        # the nose [degrees]. tidal_q is q at the separation a, following
        # the separation on an eccentric orbit, and mass_ratio = Mp / M*
        # adds the ellipsoid's offset towards the star (None: no offset):
        # ellc's "love" model. -1/3 < q < 1; None = not locked.
        self.tidal_q = None
        self.mass_ratio = None
        # a ring in the planet's equatorial plane (hybrid laws only;
        # elome.rings): inner and outer radii in units of rp, the ring's
        # projected flattening 1 - |cos i_ring|, and its normal optical
        # depth (None: opaque). theta orients it (and an oblate planet,
        # which shares it). None = no ring.
        self.ring_in = None
        self.ring_out = None
        self.ring_f = None
        self.ring_tau = None
        # starspots (hybrid laws only; elome.spots): a (K, 4) array of
        # longitude, latitude and angular radius [degrees] and contrast
        # (the spot's intensity over the photosphere's; 1 = no spot) per
        # spot, on a star with rotation period prot, spin inclination
        # istar to the line of sight [degrees; None: 90] and sky-projected
        # obliquity lam [degrees; None: 0]. Longitudes are measured at
        # spot_epoch (None: t0) from the meridian facing the observer.
        # The flux is normalised to the unspotted star. None = no spots.
        self.spots = None
        self.prot = None
        self.istar = None
        self.lam = None
        self.spot_epoch = None
        self.spot_u = None        # reserved: a limb-darkening law for spots
        # a moon (hybrid and quadratic laws; elome.moons): radius and
        # planet-moon semi-major axis in units of rp, period, mass ratio
        # M_moon / M_planet (None: 0), and its orbit's elements on the sky
        # [degrees]: inclination (None: inc) and node (None: 0) -- coplanar
        # with the planet by default -- mean argument of latitude at t0
        # less 90 (None: 0, in front of the planet), eccentricity and
        # argument of periastron (None: 0). t0, per, a, inc, ecc and w
        # are then the barycentre's. None = no moon.
        self.moon_r = None
        self.moon_a = None
        self.moon_per = None
        self.moon_q = None
        self.moon_inc = None
        self.moon_node = None
        self.moon_phase = None
        self.moon_ecc = None
        self.moon_w = None


def _u_vector(u, sets=False):
    """``params.u`` as ONE 1-D sequence of coefficients, whatever it
    arrived as -- or, with ``sets``, as a (n_sets, N) float64 array.

    A list or tuple of numbers, a numpy array and an mx.array all come
    through here, as does a list holding mx.array scalars (the way to
    differentiate one coefficient). The result is a float64 numpy vector
    for host input, the mx.array itself for a whole-array u, and for the
    mixed list the list of its validated scalars -- each converted to the
    model dtype later, on its own, so no entry borrows a sibling's dtype
    (an int mx scalar used to truncate its Python neighbours to 0).
    Anything that is not exactly one axis raises: a (n, 1) column -- a
    loadtxt slice, or a nested list -- used to pass the coefficient
    *count* and then run flux_dev_poly's batched branch as a wrong-order
    model, and a 0-d mx.array died in list() with an opaque IndexError.
    One container rule in one place is what makes "every container" true.

    ``sets`` is the array-valued ``light_curves`` form, whose u may be
    (N,) for all sets or (n_sets, N) per set; it is returned 2-D.
    """
    if u is None:
        v = np.zeros((1, 0) if sets else 0)
    elif isinstance(u, mx.array):
        v = u
    elif (isinstance(u, (list, tuple))
          and any(isinstance(x, mx.array) for x in u)):
        for x in u:
            if isinstance(x, mx.array):
                _need_scalar(x, "u")
            elif np.ndim(x) != 0:
                raise ValueError("u must be a 1-D vector; got a nested "
                                 f"entry of shape {np.shape(x)}")
        v = list(u)
    else:
        v = np.asarray(u, dtype=np.float64)
    if sets:
        v = np.asarray(v, dtype=np.float64)
        if v.ndim == 1:
            v = v[None, :]
        if v.ndim != 2:
            raise ValueError("u must be (N,) or (n_sets, N) here; got shape "
                             f"{tuple(v.shape)}")
        return v
    if np.ndim(v) != 1:
        raise ValueError(f"u must be a 1-D vector; got shape {tuple(np.shape(v))}")
    return v


def _ld_coeffs(params, conv=float, u=None) -> tuple[float, float]:
    """(u1, u2) for the quadratic core, validated. ``conv`` maps each
    value: float for the traced-scalar paths, a graph-preserving cast for
    light_curve_mx's differentiable one. ``u`` is the already-normalised
    vector when the caller has it."""
    law = params.limb_dark
    if u is None:
        u = _u_vector(params.u)
    if law == "uniform":
        if len(u) != 0:
            raise ValueError("uniform limb darkening takes no coefficients")
        return conv(0.0), conv(0.0)
    if law == "linear":
        if len(u) != 1:
            raise ValueError("linear limb darkening takes 1 coefficient")
        return conv(u[0]), conv(0.0)
    if law == "quadratic":
        if len(u) != 2:
            raise ValueError("quadratic limb darkening takes 2 coefficients")
        return conv(u[0]), conv(u[1])
    if law == "polynomial":
        if len(u) == 0:
            raise ValueError("polynomial limb darkening needs >= 1 "
                             "coefficient (use 'uniform' for none)")
        return None, None          # handled by the polynomial core
    hl = _hybrid_law(law)
    if hl is not None:
        if len(u) != hl.n_w:
            raise ValueError(f"{hl.name} takes {hl.n_w} weights; "
                             f"got {len(u)}")
        return None, None          # handled by the hybrid core
    batman_law = law in ("nonlinear", "squareroot", "logarithmic", "power2", "exponential")
    raise ValueError(
        f"limb_dark {law!r} not supported; choose from {_supported_ld()} "
        "or pass a HybridLaw."
        + (" The hybrid laws follow real stars as well as batman's four-parameter "
           "law or better, and stay exact: elome.hybrid_weights(limb_dark, u) gives "
           "hybrid4's weights for batman coefficients."
           if batman_law else ""))


def _need_scalar(x, name):
    """Every per-set field is one number. A vector would run -- each time
    sample at its own value -- or die deep in a graph with an opaque
    reshape error; a (1,) or (1, 1) would change the output's shape."""
    if x.ndim != 0:
        raise ValueError(f"{name} must be a scalar; got shape {x.shape}")


def _scalar_value(x):
    """The Python float of a 0-d mx.array, or None if it is traced.

    Under mx.compile / mx.vmap an array cannot be read -- MLX raises on
    the attempt -- while eagerly, and under mx.grad (whose inputs are plain
    arrays), it can; the read is free for a leaf and otherwise evaluates
    the upstream graph. With the shape already checked, that refusal is
    the only ValueError float() can raise here. The MLX dependency is this
    one place (pinned by test_light_curve_mx.test_scalar_value_helper).
    """
    try:
        return float(x)
    except ValueError:
        return None


def _host_ephemeris(params):
    """(t0, per) as host floats, for a float32 model's epoch fold, or None
    where either cannot be read or is no ephemeris (TransitModel._set_fold)."""
    vals = []
    for x in (params.t0, params.per):
        try:
            v = _scalar_value(x) if isinstance(x, mx.array) else float(x)
        except (TypeError, ValueError):
            return None
        if v is None or not math.isfinite(v):
            return None
        vals.append(v)
    return tuple(vals) if vals[1] > 0.0 else None


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


_ECC_MSG = "eccentricity must be in [0, 1); got {}"
# an oblate or ringed planet's orbit, and a spotted star's, is rebuilt from
# the impact parameter, whose cos i (anchored.cos_inc_from_b) holds to
# e = 0.999 (metal._E_MAX)
_ECC_MAX_SHAPED = 0.999
_ECC_MSG_SHAPED = ("eccentricity must be in [0, 0.999] for an oblate or "
                   "ringed planet or a spotted star; got {}")


def _ecc_ok(ecc, shaped):
    return (ecc >= 0.0) & ((ecc <= _ECC_MAX_SHAPED) if shaped else (ecc < 1.0))


def _check_ecc(ecc, shaped=False):
    """Reject eccentricities the model cannot represent, before they reach
    a graph that would return a plausible flat curve (e >= 1) or an
    all-NaN row (e < 0) with nothing pointing at the parameter -- or, for
    an oblate or ringed planet or a spotted star (shaped: the orbit is
    rebuilt from b), a wrong orbit (e > 0.999). A
    Python number is checked as a scalar; the batched path passes an
    array."""
    msg = _ECC_MSG_SHAPED if shaped else _ECC_MSG
    if not isinstance(ecc, np.ndarray):
        if not _ecc_ok(ecc, shaped):
            raise ValueError(msg.format(ecc))
        return
    bad = ~_ecc_ok(ecc, shaped)
    if bool(np.any(bad)):
        raise ValueError(msg.format(f"{ecc[bad][:4]} (and possibly more)"))


def _finite(v):
    return abs(v) < math.inf     # numpy and mx alike; False for NaN


_GEOM_RULES = (("rp", "rp must be >= 0", lambda v: v >= 0.0),
               ("a", "a must be > 1 (stellar radii)", lambda v: v > 1.0),
               ("per", "per must be > 0", lambda v: v > 0.0),
               # the fp32 kernels return a plausible transit for a NaN or
               # infinite t0, inc or w, where the graphs return NaN
               ("t0", "t0 must be finite", _finite),
               ("inc", "inc must be finite", _finite),
               ("w", "w must be finite", _finite))
# a spotted star's, checked with them (_geom_rules)
_PROT_RULE = ("prot", "prot (the star's rotation period) must be > 0",
              lambda v: v > 0.0)
# a secondary eclipse's (_geom_rules)
_FP_RULE = ("fp", "fp must be finite", _finite)


def _check_geometry(params, rules=_GEOM_RULES):
    """rp >= 0, a > 1, per > 0, t0, inc, w (a secondary eclipse's fp, a
    spotted star's prot > 0), all finite,
    for the readable fields -- Python numbers, numpy values, and mx.arrays
    outside a trace; returns
    the traced mx.array fields, which cannot be read (mx.compile / vmap)
    and are masked to NaN in the graph instead (_geometry_mask). A
    negative rp otherwise returns a finite, deeper, wrong transit."""
    traced = []
    for name, msg, ok in rules:
        x = getattr(params, name)
        if isinstance(x, mx.array):
            v = _scalar_value(x)
            if v is None:
                traced.append(name)
                continue
        else:
            v = x
        vals = np.atleast_1d(np.asarray(v, dtype=np.float64))
        bad = ~(np.isfinite(vals) & ok(vals))
        if bool(np.any(bad)):
            raise ValueError(f"{msg}; got {vals[bad][:4]}")
    return traced


def _check_geometry_cols(cols, rules=_GEOM_RULES):
    """_check_geometry's rules on light_curves' (n_sets,) columns."""
    for name, msg, ok in rules:
        vals = cols[name]
        bad = ~(np.isfinite(vals) & ok(vals))
        if bool(np.any(bad)):
            raise ValueError(f"{msg}; got {vals[bad][:4]}")


def _geometry_mask(traced, values, dtype):
    """1.0, or NaN where a traced field breaks its rule (_check_geometry)."""
    ok = None
    rules = {name: rule for name, _, rule
             in _GEOM_RULES + (_PROT_RULE, _FP_RULE)}
    for name in traced:
        v = values[name]
        c = mx.logical_and(rules[name](v), v == v)
        ok = c if ok is None else mx.logical_and(ok, c)
    return mx.where(ok, 1.0, float("nan")).astype(dtype)


def _ld_coeffs_batch(law, u):
    """(u1, u2) columns for the legacy laws, from a (n_sets, N) array."""
    if law == "uniform":
        z = np.zeros(u.shape[0])
        return z, z
    if law == "linear":
        return u[:, 0], np.zeros(u.shape[0])
    if law == "quadratic":
        return u[:, 0], u[:, 1]
    raise ValueError(f"unexpected law {law!r} in the batched path")


def _unpack_ld(vec, tail):
    """(u1, u2, uvec, fp) from the trailing limb-darkening + fp args."""
    if vec:
        uv, fp = tail
        return None, None, uv, fp
    u1, u2, fp = tail
    return u1, u2, None, fp


def _eclipse_split(t0, per, rp, a, ci, k=None, h=None, b=None, ew=False):
    """(mid-eclipse time, the four contact phases about it) for the contact
    rule's split of a secondary eclipse: the eclipse on (e, w) is the transit
    of the orbit turned by pi, (e, w + pi), at the impact parameter at
    occultation, so its contacts are that transit's
    (eclipse._eclipse_dev_contact has the geometry). Circular: pass ``b``;
    eccentric: (k, h), or with ``ew`` (e, w [rad]) -- the offset then from
    e cos w, smooth at e = 0.
    Like the transit's contacts these carry their gradients, so the graph's
    gradient is that of the quadrature it computes."""
    if k is None:
        return t0 + 0.5 * per, contact_offsets(rp, a, b)
    from .eclipse import _occultation_offset_dev_ew, occultation_offset_dev
    if ew:
        e, w = k, h
        flipped = anchor_constants_ew(e, w + math.pi)
        dev = _occultation_offset_dev_ew(e, w)
    else:
        from .anchored import anchor_constants
        e = k * k + h * h
        flipped = anchor_constants(-k, -h)
        dev = occultation_offset_dev(k, h)
    esw_flipped = flipped[2]
    b_occ = contact_geometry(a, e, esw_flipped, ci)[1]
    cs = contact_offsets_anchored(rp, a, b_occ, None, None, ci, consts=flipped)
    return t0 + per * (0.5 + dev), cs


def _view_size(n):
    """The padded size of an _event_view subset of n points: the first of
    64 * 2^(k/2) (k = 0, 1, ...) that holds them, so that the sizes a fit
    sees are few and the padding at most ~41%."""
    k = 0
    while True:
        size = int(round(64.0 * 2.0 ** (0.5 * k)))
        if size >= n:
            return size
        k += 1


class TransitModel:
    """Precomputes the (super)sampled time grid; ``light_curve(params)``
    evaluates the model for (possibly updated) parameters, batman-style.

    Args:
        params: TransitParams (validated here; values may change between
            light_curve calls, but the limb-darkening *law* and the
            transit type are fixed per model).
        t: times, same units as params.t0/per (absolute values are fine,
            over any baseline: they are reduced on the host in float64
            first).
        transittype: "primary" or "secondary".
        supersample_factor: average this many samples over exp_time.
        exp_time: exposure time (same units as t).
        dtype: mx.float32 (the GPU kernels, about 1e-7 in flux) or
            mx.float64 (the CPU, exact to rounding). None (default): float32
            where the Metal kernels run -- a Mac with Apple Silicon, MLX's
            default device the GPU -- and float64 elsewhere. In float32 each
            time is split on the host, in float64, into its orbit number and
            its residual from that orbit's transit (of the t0 and per given
            here), so absolute mission times keep float32's accuracy over
            any baseline, and a later call's t0 and per move the residuals
            exactly. A spotted star, which turns with prot rather than per,
            keeps times re-centred on their midpoint instead, and loses
            float32 precision over hundreds of orbits.
        integration: "supersample" (batman's rule) or "contact"
            (Gauss-Legendre on windows split at the contact times).
        n_gl: Gauss-Legendre nodes per piece for "contact" (7 here; the
            sampler API and the anvil models default to 5).
        use_metal: float32 may use the fused Metal kernels (default);
            False runs the float32 MLX graph instead, as on a machine
            without Metal.
        max_err, nthreads, fac: batman's, accepted so that batman scripts
            run unchanged, and ignored: every law here is a closed form,
            with no numerical integration to tune or thread.
    """

    def __init__(self, params, t, transittype: str = "primary",
                 supersample_factor: int = 1, exp_time: float = 0.0,
                 dtype=None, use_metal: bool = True,
                 integration: str = "supersample", n_gl: int = 7,
                 max_err=None, nthreads=None, fac=None):
        _ld_coeffs(params)  # validate law/coefficients early
        if transittype not in ("primary", "secondary"):
            raise ValueError("transittype must be 'primary' or 'secondary'")
        if transittype == "secondary" and params.fp is None:
            raise ValueError("secondary eclipse needs params.fp")
        if supersample_factor > 1 and exp_time <= 0.0:
            raise ValueError("supersampling needs exp_time > 0")
        if integration not in ("supersample", "contact"):
            raise ValueError('integration must be "supersample" or "contact"')
        if integration == "contact":
            if exp_time <= 0.0:
                raise ValueError("contact integration needs exp_time > 0")
            if supersample_factor > 1:
                raise ValueError("supersample_factor is for "
                                 "integration='supersample'; the contact rule "
                                 "sets its accuracy with n_gl")
            if int(n_gl) < 1:
                raise ValueError(f"n_gl must be >= 1; got {n_gl}")
        self.integration = integration
        self.n_gl = int(n_gl)
        self.transittype = transittype
        # oblate planet: fixed per model, like the law (its own graphs)
        self._tidal = _is_tidal(params)
        self._oblate = _is_oblate(params) or self._tidal
        self._ringed = _is_ringed(params)
        self._spotted = _is_spotted(params)
        self._mooned = _is_mooned(params)
        self._shaped = self._oblate or self._ringed
        # the orbit rebuilt from b: e capped at 0.999 (_check_ecc)
        self._from_b = self._shaped or self._spotted
        self._geom_rules = (_GEOM_RULES
                            + ((_PROT_RULE,) if self._spotted else ())
                            + ((_FP_RULE,) if transittype == "secondary"
                               else ()))
        self._batch_keys = self._BATCH_KEYS + (
            ("f", "theta") + _RING_FIELDS if self._ringed
            else ("tidal_q", "theta", "mass_ratio") if self._tidal
            else ("f", "theta") if self._oblate
            else _SPOT_FIELDS if self._spotted
            else _MOON_FIELDS if self._mooned else ())
        self._n_spots = 0
        if self._tidal:
            if _is_oblate(params) or self._ringed or self._spotted:
                raise ValueError("params.tidal_q is the planet's shape: leave "
                                 "params.f, params.ring_in and params.spots "
                                 "None")
            if transittype != "primary":
                raise ValueError("a tidally locked planet (params.tidal_q) "
                                 "is primary-transit only")
            if _hybrid_law(params.limb_dark) is None:
                raise ValueError("a tidally locked planet (params.tidal_q) "
                                 "takes a hybrid law: limb_dark='hybrid2' | "
                                 "'hybrid4' | 'hybrid5'")
        if self._spotted:
            if self._shaped:
                raise ValueError("spots are for a spherical planet: leave "
                                 "params.f and params.ring_in None")
            if _hybrid_law(params.limb_dark) is None:
                raise ValueError("a spotted star (params.spots) takes a "
                                 "hybrid law: limb_dark='hybrid2' | "
                                 "'hybrid4' | 'hybrid5'")
            if transittype != "primary":
                raise ValueError("a spotted star is primary-transit only")
            if params.spot_u is not None:
                raise ValueError("params.spot_u is reserved; spots take the "
                                 "photosphere's law times their contrast")
            self._n_spots = _spot_shape(params.spots)[-2]
        if self._ringed:
            if _hybrid_law(params.limb_dark) is None:
                raise ValueError("a ringed planet (params.ring_in) takes a "
                                 "hybrid law: limb_dark='hybrid2' | "
                                 "'hybrid4' | 'hybrid5'")
            if transittype != "primary":
                raise ValueError("a ringed planet is primary-transit only")
        elif self._oblate and transittype == "primary":
            # (a secondary eclipse sees the planet as a uniform disc, so it
            # takes any law and ignores it, as the spherical one does)
            if _hybrid_law(params.limb_dark) is None:
                raise ValueError("an oblate planet (params.f) takes a hybrid "
                                 "law: limb_dark='hybrid2' | 'hybrid4' | "
                                 "'hybrid5'")
        if self._mooned:
            if self._oblate or self._ringed or self._spotted:
                raise ValueError("a moon is for a spherical planet on an "
                                 "unspotted star: leave params.f, "
                                 "params.tidal_q, params.ring_in and "
                                 "params.spots None")
            if transittype != "primary":
                raise ValueError("a planet with a moon is primary-transit only")
            if (_hybrid_law(params.limb_dark) is None
                    and params.limb_dark not in ("uniform", "linear", "quadratic")):
                raise ValueError("a planet with a moon takes a hybrid law "
                                 "(exact) or the uniform, linear or quadratic "
                                 f"law; got {params.limb_dark!r}")
        self.limb_dark = params.limb_dark
        # a hybrid law is resolved ONCE, here: every graph this model traces
        # uses this definition, whatever the registry does afterwards
        self._hlaw = _hybrid_law(params.limb_dark)
        # vector laws (polynomial, hybrid): the coefficient count is fixed
        # per model, baked into the compiled graph
        self._n_vec = (len(_u_vector(params.u))
                       if _is_vector_law(params.limb_dark) else 0)
        if dtype is None:
            # float32 where the GPU kernels run, the float64 graph elsewhere
            dtype = mx.float32 if _gpu_stream_active() and metal_available() else mx.float64
        self.dtype = dtype
        self._stream = mx.cpu if self.dtype == mx.float64 else None
        # fused Metal kernel for fp32 GPU evaluation (falls back on its
        # own for fp64/CPU, so leaving this True is always safe)
        self._use_metal = bool(use_metal)

        t = np.asarray(t, dtype=np.float64)
        self.t = t
        self._params0 = copy.copy(params)      # for get_true_anomaly, as batman
        self.supersample_factor = int(supersample_factor)
        self.exp_time = float(exp_time)
        if self.supersample_factor > 1 and integration == "supersample":
            n = self.supersample_factor
            # batman convention: endpoint-inclusive uniform samples
            offs = np.linspace(-0.5 * self.exp_time, 0.5 * self.exp_time, n)
            t_super = (t[:, None] + offs[None, :]).ravel()
        else:
            t_super = t
        self._t_super = t_super
        # (6) Absolute mission time stamps cannot survive float32: a TESS
        # BTJD of ~2500 d has an fp32 ulp of 2.4e-4 d (21 s), Kepler's
        # BJD-2454833 is similar and raw BJD (2.457e6 d) has a 0.25 d ulp.
        # So for any non-float64 dtype the grid is re-centred on a float64
        # reference HERE, on the host, and t0 is shifted by the same
        # amount at every call site -- exactly what epoch_center_times does
        # for the anvil path. The fp32 graph then only ever sees O(baseline)
        # numbers. float64 keeps a zero offset so its heavily-tested
        # round-off behaviour is untouched.
        self._t_ref = (0.0 if self.dtype == mx.float64
                       else float(0.5 * (t_super.min() + t_super.max())))
        self._t_np = t_super - self._t_ref
        self._t_mx = mx.array(self._t_np, dtype=self.dtype)
        # t0 - t_ref is also folded by whole periods (_prep), or float32
        # carries the distance to t0 into every phase: ~5e-7 in flux per
        # orbit between t0 and the data. A host t0 and per fold by their
        # own count; an mx.array one (which may be traced) by this one,
        # from the parameters the model was built with.
        self._n_fold = 0
        # (7) A periodic model's float32 times are then folded per point
        # (_set_fold): each time is replaced by its residual from its own
        # transit of the build ephemeris, so the device never sees more
        # than half a period, however long the baseline. Not where the
        # signal is not periodic in per: a spotted star turns with prot,
        # and a moon's route keeps its own references (_moon_setup).
        self._fold = None
        if self._t_ref != 0.0 and not (self._spotted or self._mooned):
            ref = _host_ephemeris(params)
            if ref is not None:
                self._set_fold(*ref)
        if self._t_ref != 0.0:
            try:
                n = round((float(params.t0) - self._t_ref) / float(params.per))
                self._n_fold = n if abs(n) < 2 ** 52 else 0
            except (TypeError, ValueError, ZeroDivisionError, OverflowError):
                pass
        self._compiled_sets = {}
        self._large = None
        self._moon_ref = self._moon_setup(params) if self._mooned else None

    # -- the per-point epoch fold of a float32 model ----------------------
    #
    # Every float32 route sees time only through (t - t0) modulo the
    # period. So with the build ephemeris (t0_b, per_b) each time is held
    # as t = t0_b + k per_b + d, k its orbit number (exact in float32 below
    # 2^24) and d its residual (|d| <= per_b / 2), split in float64 on the
    # host. A call at (t0, per) is then evaluated at the time
    #     d - k (per - per_b),  with t0 - t0_b (less whole periods) for t0,
    # which differs from t - t0 by whole periods of per. Both terms are
    # small, so float32 resolves them as it resolves a time near t0 -- the
    # anvil data contract (orbit.epoch_center_times). per - per_b is formed
    # in float64 for a host period (k multiplies its error) and exactly in
    # float32 for a float32 array, which is differentiable (_fold_offset).
    # The fused model kernel takes (d, k) and per - per_b natively.

    _REFOLD = 0.25     # refold when |k (per - per_b)| could pass this many periods

    def _set_fold(self, t0_b, per_b):
        """Fold this model's times on the ephemeris (t0_b, per_b): host
        float64 throughout. False (and nothing changed) where it cannot."""
        k = np.round((self._t_super - t0_b) / per_b)
        if not np.all(np.isfinite(k)) or np.max(np.abs(k)) >= 2 ** 24:
            return False
        d = self._t_super - t0_b - k * per_b
        self._fold = (float(t0_b), float(per_b))
        self._k_max = float(np.max(np.abs(k)))
        self._t_ref = float(t0_b)           # _prep folds t0 - t0_b by periods
        self._t_np = self._t_super - self._t_ref
        # one (2, m) buffer: the model kernel takes it whole, every other
        # route its rows d and k as views of it -- range slices of the flat
        # buffer (an integer index, xdat[0], copies)
        m = d.size
        pair = np.empty((2, m), np.float32 if self.dtype == mx.float32 else np.float64)
        pair[0], pair[1] = d, k
        self._xdat = mx.array(pair, dtype=self.dtype)
        flat = self._xdat.reshape(-1)
        self._t_mx, self._k_mx = flat[:m], flat[m:]
        mx.eval(self._t_mx, self._k_mx)
        hi = float(np.float32(per_b))
        self._per_hi, self._per_lo = hi, float(np.float32(per_b - hi))
        # the model kernel holds per_b as a constant: graphs traced on an
        # earlier fold must go
        self._compiled_sets = {}
        return True

    def _refold(self, t0, per):
        """Refold on host values (t0, per) when the call's period is so far
        from the fold's that k (per - per_b) would grow past _REFOLD
        periods, and float32 would carry it into every phase."""
        if self._fold is None:
            return
        try:
            t0, per = float(t0), float(per)
        except (TypeError, ValueError):
            return
        per_b = self._fold[1]
        if not (math.isfinite(t0) and math.isfinite(per) and per > 0.0):
            return
        if self._k_max * abs(per - per_b) > self._REFOLD * per_b:
            self._set_fold(t0, per)

    def _fold_offset(self, per_in, is_arr):
        """per - per_b in the model dtype, or None where it is exactly 0:
        float64 on the host for a host period, and for a float32 array
        (per - hi) - lo, hi + lo = per_b: per - hi is exact (Sterbenz), so
        the difference is exact to rounding and stays in the graph."""
        per_b = self._fold[1]
        if not is_arr(per_in):
            off = float(per_in) - per_b
            return None if off == 0.0 else mx.array(off, dtype=self.dtype)
        if per_in.dtype == mx.float64:
            with mx.stream(mx.cpu):
                return (per_in - per_b).astype(self.dtype)
        p = per_in.astype(self.dtype)
        return (p - self._per_hi) - self._per_lo

    def _dev_times(self, per_in, is_arr):
        """The times a single-set route evaluates: self._t_mx, less
        k (per - per_b) on a folded model. The oblate and ringed routes
        take these, the spherical ones _shifted."""
        if self._fold is None:
            return self._t_mx
        off = self._fold_offset(per_in, is_arr)
        return self._t_mx if off is None else self._t_mx - self._k_mx * off

    def _shifted(self, fn, off):
        """A compiled spherical model ``fn(tt, *rest)``, or, where ``off``
        = per - per_b is not None, fn on the times tt - k off with that
        shift inside a compiled trace around it: MLX traces a compiled
        function called under another's trace into the outer one, so the
        shift fuses with fn's own first step (tt - t0) instead of running
        as two passes over the times of its own (0.1 ms at 2e6 points).
        Only for fn already compiled whole -- the oblate and ring models
        are not always (_oblate_fn, _ring_fn), and take _dev_times."""
        if off is None:
            return fn
        key = ("shift", fn)
        w = self._compiled.get(key)
        if w is None:
            def shift(tt, k, off, *rest):
                return fn(tt - k * off, *rest)
            w = self._compiled[key] = mx.compile(shift)
        k = self._k_mx
        return lambda tt, *rest: w(tt, k, off, *rest)

    def _moon_setup(self, params):
        """The moon route's host data: references (t0, per, moon_per) taken
        from the construction parameters, and each time's residual from
        its reference transit, orbit number and the moon's reference
        turns (moons_tau), all float64."""
        from .moons import moon_turns_ref
        from .orbit import epoch_center_times

        def host(name):
            x = getattr(params, name)
            v = _scalar_value(x) if isinstance(x, mx.array) else x
            if v is None:
                raise ValueError(f"params.{name} must be set (and readable) "
                                 "when a model with a moon is built")
            return float(v)
        t0, per, mper = host("t0"), host("per"), host("moon_per")
        if not (math.isfinite(mper) and mper > 0.0):
            raise ValueError("params.moon_per must be finite and > 0")
        ep = epoch_center_times(self._t_super, t0, per)
        return t0, per, mper, ep[0], ep[1], moon_turns_ref(ep[1], per, mper)

    @property
    def use_metal(self) -> bool:
        """Whether float32 evaluation may use the fused Metal kernels."""
        return self._use_metal

    @use_metal.setter
    def use_metal(self, value):
        # the choice is baked into graphs as they are traced (a kernel or
        # the graph core, per law and orbit), so a change drops them all
        value = bool(value)
        if value != self._use_metal:
            self._compiled_sets = {}
        self._use_metal = value

    @property
    def _compiled(self):
        """The compiled graphs for the large_occultors flag of the latest
        evaluation (_model_eval and light_curves set it, and declare it
        while they trace): a hybrid law's graph is traced with or without
        the large-occultor form of its even columns, and the two must
        never share a trace."""
        return self._compiled_sets.setdefault(self._large, {})

    def _large_flag(self, rp, f=None, ring_out=None, ecc=None):
        """The large_occultors flag for this evaluation: may an occultor's
        outline exceed the star -- r for a spherical planet, crossing spots
        or not, and r max(ring_out, 1 / sqrt(1 - f)) for a ringed one?
        Declared for the hybrid laws' spherical, spotted and ringed models
        (the ones with a large-occultor form); None when a value is
        traced. For an oblate or locked planet (f holding tidal_q, with the
        orbit's ecc), True where the outline may leave the two-crossing
        domain (oblate._large_outline, oblate_tau._large_tidal), and None
        otherwise -- also where a value is traced, whose two-crossing
        columns are then NaN beyond that domain."""
        if self._hlaw is None or rp is None:
            return None

        def host(v):
            if isinstance(v, mx.array):
                return _scalar_value(v) if v.ndim == 0 else None
            return np.asarray(v, dtype=np.float64)
        R = host(rp)
        if R is None:
            return None
        if self._oblate and not self._ringed:
            F = host(f)
            if F is None:
                return None
            if self._tidal:
                # the orbit shapes a locked planet's outline only
                E = host(0.0 if ecc is None else ecc)
                if E is None:
                    return None
                from .oblate_tau import _large_tidal
                large = _large_tidal(R, F, E if np.any(E > 0.0) else None)
            else:
                from .oblate import _large_outline
                large = _large_outline(R, F)
            return True if large else None
        if self._ringed:
            ro = host(ring_out)
            fv = host(0.0 if f is None else f)
            if ro is None or fv is None:
                return None
            R = R * np.maximum(ro, 1.0 / np.sqrt(1.0 - fv))
        return bool(np.max(R) > 1.0)

    def _require(self, get, names):
        """Raise for a parameter left as None: batched or not, a missing
        field must not become a plausible light curve."""
        for name in names:
            if get(name) is None:
                raise ValueError(f"params.{name} is not set")

    def _required_fields(self):
        names = ["t0", "per", "rp", "a", "inc", "ecc", "w"]
        if self.transittype == "secondary":
            names.append("fp")
        if self._oblate:
            names.append("tidal_q" if self._tidal else "f")
        if self._ringed:
            names += ["ring_in", "ring_out", "ring_f"]
        if self._spotted:
            names.append("prot")
        if self._mooned:
            names += ["moon_r", "moon_a", "moon_per"]
        return names

    # -- internals ---------------------------------------------------------
    #
    # light_curve runs through mx.compile'd graphs (kernel fusion is
    # worth ~2x+ over eager MLX here). Parameters enter as *traced 0-d
    # arrays*, so batman-style parameter updates between calls reuse the
    # same compiled kernels — only the circular/eccentric branch (a
    # Python-level dispatch on ecc == 0) selects between two graphs,
    # built lazily and cached per model.

    def _photom(self, z, front, rp, u1, u2, fp, uvec=None):
        if self.transittype == "primary":
            # far side pushed past 1 + rp for any rp (2 + z cleared the
            # star only for rp <= 1)
            z_eff = mx.where(front, z, z + 2.0 * (1.0 + rp))
            if uvec is not None:          # a vector law: polynomial or hybrid
                if self.limb_dark == "polynomial":
                    return 1.0 + flux_dev_poly(z_eff, rp, uvec,
                                               n_max=self._n_vec)
                return 1.0 + self._hybrid_dev(z_eff, rp, uvec)
            # use_metal=False: the analytic core (flux_dev_metal's own
            # fallback), not flux_dev, whose reverse mode is NaN at r = 0
            # and at r = 1, z = 0
            core = flux_dev_metal if self.use_metal else flux_dev_analytic
            if core is flux_dev_metal and z_eff.ndim == 3:
                # light_curves' contact rule: (n_sets, m, nodes) with (n, 1, 1)
                # parameters. The kernel takes (n, m) with a value per row,
                # so fold the node axis into the points (as _hybrid_dev does)
                n = z_eff.shape[0]

                def row(c):              # (n, 1): the kernel and the graph
                    return (mx.reshape(c, (n, 1)) if isinstance(c, mx.array)
                            and c.size == n else c)
                dev = core(mx.reshape(z_eff, (n, -1)), row(rp), row(u1),
                           row(u2))
                return 1.0 + mx.reshape(dev, z_eff.shape)
            return 1.0 + core(z_eff, rp, u1, u2)
        z_eff = mx.where(front, z + 2.0 * (1.0 + rp), z)
        s0d, _, _ = sn_dev(z_eff, rp)
        # visible fraction of the (uniform) planet disk; rp = 0 is a point
        # planet, always fully visible (0/0 otherwise; the safe denominator
        # keeps the gradient finite there too)
        if isinstance(rp, (int, float)):
            if rp == 0.0:
                return 1.0 + fp + 0.0 * z
            return 1.0 + fp * (1.0 + s0d / (math.pi * rp * rp))
        pos = rp > 0.0
        den = mx.where(pos, math.pi * rp * rp, 1.0)
        return 1.0 + fp * mx.where(pos, 1.0 + s0d / den, 1.0)

    def _hybrid_dev(self, z, rp, uvec):
        """F - 1 for a hybrid law on separations ``z``: the fused z-input
        kernel (metal_hybrid) wherever it can run -- the role flux_dev_metal
        plays for the quadratic law -- and hybrid.py's graph otherwise.
        (Where it can run, only the (e, w) orbit gets here: the circular and
        (k, h) orbits take the tau kernel, _sph_tau_fn.)

        The decision is _kernel_usable's, taken here, inside the trace,
        from the active stream (mx.compile keeps one trace per stream, so
        a graph first traced on the CPU stream is retraced, kernel and
        all, on the GPU; no cache key is needed). An fp32 model on the CPU
        stream, a Metal-less machine and use_metal=False therefore run one
        and the same graph, bitwise.

        The kernel takes (n, m) points with r and the weights per row, so
        the shapes are flattened onto that: one row for a single parameter
        set (any node axes folded into m), n rows for light_curves' sets.
        r goes through as is: the entry point's canonicaliser takes a
        scalar or anything of size n (light_curves' contact path hands it
        (n, 1, 1)). One radius with one set of weights -- (n_w,) or a
        (1, n_w) row -- is one row of the grid, never a row per point.
        """
        law = self._hlaw
        if not self._kernel_usable():
            return flux_dev_hybrid(z, rp, uvec, law)
        n_w = law.n_w
        one_set = ((not isinstance(rp, mx.array) or rp.size == 1)
                   and uvec.size == n_w)
        if one_set:                        # (n_w,) or a (1, n_w) row
            out = flux_dev_metal_hybrid(mx.reshape(z, (-1,)), rp, law,
                                        mx.reshape(uvec, (-1,)))
        else:
            n = z.shape[0]
            w = (mx.reshape(uvec, (uvec.shape[0], -1)) if uvec.ndim >= 2
                 else uvec)
            out = flux_dev_metal_hybrid(mx.reshape(z, (n, -1)), rp, law, w)
        return mx.reshape(out, z.shape)

    def _kernel_usable(self) -> bool:
        """Can a fused kernel run *here*: fp32, a usable Metal device, the
        GPU stream active, and not switched off. Asked before tracing by
        _get_compiled for the fused *model* kernel (whose reach -- primary
        transits, quadratic limb darkening, no contact rule -- is stated
        beside the branches it governs, and whose answer is in the cache
        key), and inside the trace by _hybrid_dev for the hybrid z-kernel.
        """
        if not self.use_metal:
            return False
        if self.dtype != mx.float32:
            return False
        return metal_available() and _gpu_stream_active()

    def _model_kernel(self, ew: bool = False) -> bool:
        """Does _get_compiled serve this model with the fused *model*
        kernel? Primary transits with a quadratic-family law, on the (k, h)
        or circular graph, without the contact rule, where a kernel can
        run (see _get_compiled)."""
        return (not ew and not self._n_vec and self.transittype == "primary"
                and self.integration != "contact" and self._kernel_usable())

    def _get_compiled(self, circular: bool, ew: bool = False):
        """The compiled model graph, (t, *params) -> flux with ``t`` the
        times (self._t_mx, or the subset _event_view selects). ``ew``
        selects, for the eccentric graphs, (e, w [rad]) inputs in place of
        (k, h) -- light_curve_mx's differentiable route, exact at e = 0
        (anchored.anchor_constants_ew). With ew=False every graph is
        exactly what it always was."""
        vec = bool(self._n_vec)
        # The kernel decision depends on the *active* stream, so it is part
        # of the key: a graph first built under the CPU stream (an fp64
        # gradient, say) must not be the one every later GPU call reuses.
        # It enters the key only where a kernel branch below is reachable,
        # so a graph the kernel never serves is compiled once, not once
        # per stream. This is THE statement of what the *model* kernel
        # serves: primary transits with quadratic limb darkening, on the
        # (k, h) or circular graph, without the contact rule. Where a kernel
        # can run, the eclipse, the hybrid laws and the contact rule on
        # those orbits take the tau kernels instead (_sph_tau_fn, chosen in
        # _model_eval before any graph here). Every other fp32 graph -- the
        # (e, w) orbit, or a kernel-less stream -- reaches a z-input kernel
        # (quadratic or hybrid) through _photom, decided inside the trace,
        # which mx.compile keeps per stream: no key needed.
        contact = self.integration == "contact"
        kern = self._model_kernel(ew)
        key = "ew" if ew else (circular, kern)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        if ew:
            circular = False

        def consts(k, h):
            """Keyword for the anchored helpers: nothing in (k, h) mode,
            so those graphs are unchanged; the (e, w) constants else."""
            return dict(consts=anchor_constants_ew(k, h)) if ew else {}

        if contact:
            # Node times depend on the parameters (the contacts move), so
            # the grid is rebuilt inside the compiled graph each call and
            # `t` stays the exposure mid-times.
            n_gl = self.n_gl
            ex = self.exp_time

            def _avg(z, front, rp, u1, u2, fp, uv, w):
                f = self._photom(z, front, rp, u1, u2, fp, uvec=uv)
                return mx.sum(f * w, axis=1)

            eclipse = self.transittype == "secondary"

            if circular:
                def raw(t, t0, per, a, b, rp, *ld_fp):
                    u1, u2, uv, fp = _unpack_ld(vec, ld_fp)
                    ci = b / a
                    if eclipse:
                        centre, cs = _eclipse_split(t0, per, rp, a, ci, b=b)
                    else:
                        centre, cs = t0, contact_offsets(rp, a, b)
                    T, W = exposure_nodes(t, centre, per, ex, cs, n_gl,
                                          dtype=self.dtype)
                    phase = (2.0 * math.pi) * (T - t0) / per
                    sphi, cphi = sincos(phase)
                    z = mx.sqrt(mx.maximum((a * sphi) ** 2 + (b * cphi) ** 2,
                                           1e-24))
                    return _avg(z, cphi > 0.0, rp, u1, u2, fp, uv, W)
            else:
                def raw(t, t0, per, a, k, h, ci, rp, *ld_fp):
                    u1, u2, uv, fp = _unpack_ld(vec, ld_fp)
                    kw = consts(k, h)
                    if ew:
                        e, esw = kw["consts"][0], kw["consts"][2]
                    else:
                        e = k * k + h * h
                        esw = h * mx.sqrt(mx.maximum(e, 1e-30))  # e sin w
                    if eclipse:
                        centre, cs = _eclipse_split(t0, per, rp, a, ci, k, h,
                                                    ew=ew)
                    else:
                        b_conj = contact_geometry(a, e, esw, ci)[1]
                        centre = t0
                        cs = contact_offsets_anchored(rp, a, b_conj, k, h, ci,
                                                      **kw)
                    T, W = exposure_nodes(t, centre, per, ex, cs, n_gl,
                                          dtype=self.dtype)
                    phi = (2.0 * math.pi) * (T - t0) / per
                    z, front = separation_anchored(phi, k, h, a, ci, **kw)
                    return _avg(z, front, rp, u1, u2, fp, uv, W)

        elif circular and vec:
            def raw(t, t0, per, a, b, rp, uv, fp):
                phase = (2.0 * math.pi) * (t - t0) / per
                sphi, cphi = sincos(phase)
                z = mx.sqrt(mx.maximum((a * sphi) ** 2 + (b * cphi) ** 2,
                                       1e-24))
                return self._photom(z, cphi > 0.0, rp, None, None, fp,
                                    uvec=uv)
        elif vec:
            def raw(t, t0, per, a, k, h, ci, rp, uv, fp):
                phi = (2.0 * math.pi) * (t - t0) / per
                z, front = separation_anchored(phi, k, h, a, ci,
                                               **consts(k, h))
                return self._photom(z, front, rp, None, None, fp, uvec=uv)
        elif circular and kern:
            # Circular orbit on the SAME fused kernel as the eccentric one:
            # k = h = 0 and cos i = b / a. Exact (the anchored orbit
            # degenerates to the circular one) and the kernel skips the
            # Kepler solve on e == 0 chains. See the eccentric branch below
            # for why period_ref is 0 and the period rides p_off.
            from .anchored import pack_orbit_constants
            from .metal import make_model_core_metal
            fold = self._fold
            core = make_model_core_metal(0.0 if fold is None else fold[1])

            def raw(t, t0, per, a, b, rp, u1, u2, fp):
                # folded (_set_fold): t is (d, k) and per is per - per_b
                xdat = t if fold is not None else mx.stack([t, mx.zeros_like(t)])
                m = xdat.shape[1]

                def col(v):
                    return mx.reshape(v, (1,))
                zero = mx.zeros((1,), dtype=self.dtype)
                orb = pack_orbit_constants(zero, zero, col(b / a))
                dev = core(xdat, col(t0), col(per), col(rp), col(a), orb,
                           col(u1), col(u2))
                return 1.0 + mx.reshape(dev, (m,))
        elif circular:
            def raw(t, t0, per, a, b, rp, u1, u2, fp):
                phase = (2.0 * math.pi) * (t - t0) / per
                sphi, cphi = sincos(phase)
                z = mx.sqrt(mx.maximum((a * sphi) ** 2 + (b * cphi) ** 2,
                                       1e-24))
                return self._photom(z, cphi > 0.0, rp, u1, u2, fp)
        elif kern and not ew:
            # Whole eccentric model in one kernel. (Not on the (e, w) route:
            # the kernel skips its seven eccentric-only gradient slots on
            # e == 0 chains, which is exact for (k, h) -- whose Jacobian
            # vanishes there -- but not for (e, w), where d(e cos w)/de =
            # cos w. The graph below carries every slot.) The anchored Kepler
            # solve as graph ops streams a lot of intermediates: measured
            # 0.23 Gpt/s against the kernel's 2.3, so this is ~10x at
            # large N.
            #
            # period_ref is baked into the kernel factory as a constant,
            # which would defeat batman-style parameter updates — so it
            # is set to zero and the period is carried by the *traced*
            # p_off input instead. With the epoch column k = 0 that is
            # exactly equivalent, gradients included: the kernel's
            # dphi/dp_off = 2 pi ((-k - n_w) P - tau_w) / P^2 reduces to
            # dphi/dP for k = 0.
            from .anchored import pack_orbit_constants
            from .metal import make_model_core_metal
            fold = self._fold
            core = make_model_core_metal(0.0 if fold is None else fold[1])

            def raw(t, t0, per, a, k, h, ci, rp, u1, u2, fp):
                # folded (_set_fold): t is (d, k) and per is per - per_b
                xdat = t if fold is not None else mx.stack([t, mx.zeros_like(t)])
                m = xdat.shape[1]

                def col(v):
                    return mx.reshape(v, (1,))
                orb = pack_orbit_constants(col(k), col(h), col(ci))
                dev = core(xdat, col(t0), col(per), col(rp), col(a), orb,
                           col(u1), col(u2))
                return 1.0 + mx.reshape(dev, (m,))
        else:
            # transit-anchored: phi is measured straight from t0, so no
            # mean-anomaly-at-transit offset is needed, and float32 stays
            # accurate all the way to e = 0 (see anchored.py).
            def raw(t, t0, per, a, k, h, ci, rp, u1, u2, fp):
                phi = (2.0 * math.pi) * (t - t0) / per
                z, front = separation_anchored(phi, k, h, a, ci,
                                               **consts(k, h))
                return self._photom(z, front, rp, u1, u2, fp)

        fn = mx.compile(raw)
        self._compiled[key] = fn
        return fn

    # -- evaluating only the times an event can touch ---------------------
    #
    # A graph (float64, and so the float64 path on every platform)
    # evaluates every time in full, where the float32 kernels skip the
    # points out of any event. With the orbit readable on the host,
    # _event_view picks the times that can be in the model's event -- the
    # transit, on the near side, or the eclipse, on the far side -- and
    # the graph runs on those alone. The pick is conservative and cheap:
    # on the sky z^2 = r^2 (cos^2 i + sin^2 i sin^2(nu - nu_c)), with nu_c
    # the true anomaly at conjunction, so with r_min the nearest approach
    # to the star around the event and R the occultor's largest radius, a
    # point whose true anomaly is far enough from the event's is out of
    # it, and the mean anomaly moves at most (1 - e^2)^(3/2) /
    # (1 + e cos nu)^2 times as fast as the true one. The subset is padded
    # to one of a few sizes, so that a fit retraces only a few times, with
    # copies of the point farthest from the event; every other point takes
    # the value at that padded slot, which is the graph's own out-of-event
    # flux, so the result is the full graph's (bit for bit, but for the
    # contact rule's rounding, ~1e-16).

    def _view_extent(self, rp, f=None, ring_out=None):
        """The occultor's largest radius on the sky, from host values
        (numbers or (n_sets,) arrays), or None where it cannot be bounded:
        a spotted star, whose flux changes out of transit, and a tidally
        locked planet."""
        if self._spotted or self._tidal:
            return None
        rp = np.asarray(rp, dtype=np.float64)
        if not (self._oblate or self._ringed):
            return rp
        R = rp / np.sqrt(1.0 - np.asarray(0.0 if f is None else f,
                                          dtype=np.float64))
        if self._ringed:
            R = np.maximum(R, rp * np.asarray(ring_out, dtype=np.float64))
        return R

    def _event_view(self, params):
        """light_curve's _view: the host values of params, or None (all
        times) where one is traced -- inside a caller's mx.compile or
        mx.vmap; eagerly and under mx.grad they can be read."""
        if self.dtype != mx.float64 or self._spotted or self._tidal:
            return None
        names = ("t0", "per", "a", "inc", "ecc", "w", "rp")
        if self._oblate or self._ringed:
            names += ("f",)
        if self._ringed:
            names += ("ring_out",)
        vals = {}
        for name in names:
            x = getattr(params, name)
            if x is None:                   # an unset f: a spherical ring host
                vals[name] = None
                continue
            v = _scalar_value(x) if isinstance(x, mx.array) else float(x)
            if v is None:
                return None
            vals[name] = v
        R = self._view_extent(vals["rp"], vals.get("f"), vals.get("ring_out"))
        return self._view(vals["t0"], vals["per"], vals["a"], vals["inc"],
                          vals["ecc"], vals["w"], R)

    def _view(self, t0, per, a, inc, e, w, R):
        """(times, gather index) for the subset of this model's times that
        the event of any of the given parameter sets (numbers or (n_sets,)
        arrays; angles in degrees) can touch, or None to evaluate them all.
        Float64 only: the float32 kernels skip on their own."""
        if self.dtype != mx.float64 or R is None:
            return None
        t0, per, a, inc, e, w, R = (np.atleast_1d(np.asarray(v, np.float64))
                                    for v in (t0, per, a, inc, e, w, R))
        # a window about the event that surely holds it, from z >= a (1 - e)
        # |sin(nu - nu_c)|; refined below
        s0 = (1.0 + R) / (a * (1.0 - e))
        if not bool(np.all(s0 < 1.0)):
            return None
        two = 2.0 * np.pi
        nu_c = 0.5 * np.pi - np.radians(w)

        def mean_anom(nu):
            E = 2.0 * np.arctan2(np.sqrt(1.0 - e) * np.sin(0.5 * nu),
                                 np.sqrt(1.0 + e) * np.cos(0.5 * nu))
            return E - e * np.sin(E)
        # a transit only where the planet is in front, an eclipse only
        # where it is behind: elsewhere the flux is the out-of-event value
        if self.transittype == "primary":
            nu, m_ev = nu_c, 0.0
        else:
            nu = nu_c + np.pi
            m_ev = mean_anom(nu) - mean_anom(nu_c)
        # within the window: the range of cos nu, so the nearest approach
        # and the fastest dM/dnu
        dn = np.arcsin(s0)
        lo, hi = nu - dn, nu + dn
        c_max = np.where(np.ceil(lo / two) <= np.floor(hi / two), 1.0,
                         np.maximum(np.cos(lo), np.cos(hi)))
        c_min = np.where(np.ceil((lo - np.pi) / two)
                         <= np.floor((hi - np.pi) / two), -1.0,
                         np.minimum(np.cos(lo), np.cos(hi)))
        r_min = a * (1.0 - e * e) / (1.0 + e * c_max)
        gain = (1.0 - e * e) ** 1.5 / (1.0 + e * c_min) ** 2
        ci2 = np.cos(np.radians(inc)) ** 2
        num = ((1.0 + R) / r_min) ** 2 * (1.0 + 1e-9) - ci2
        s2 = np.clip(num / np.maximum(1.0 - ci2, 1e-300), 0.0, 1.0)
        dm = np.arcsin(np.sqrt(s2)) * gain * (1.0 + 1e-6) + 1e-9
        if self.integration == "contact":
            dm = dm + np.pi * self.exp_time / per
        dm = np.where(num > 0.0, dm, -1.0)  # -1: the orbit misses the star
        t = self._t_np + self._t_ref
        m_ev = np.broadcast_to(m_ev, t0.shape)
        live = np.flatnonzero(dm > 0.0)
        q = np.full(t.size, np.inf)
        step = max(1, (1 << 20) // t.size)          # ~1e6 elements at a time
        for j in range(0, live.size, step):
            i = live[j:j + step, None]
            x = (two / per[i]) * (t[None, :] - t0[i]) - m_ev[i]
            q = np.minimum(q, np.min(np.abs(x - two * np.round(x / two))
                                     / dm[i], axis=0))
        keep = q <= 1.0
        n, n_keep = q.size, int(np.count_nonzero(keep))
        size = _view_size(n_keep + 1)
        if size >= n:
            return None
        # the padding: the point farthest from every set's event
        idx = np.full(size, int(np.argmax(q)), dtype=np.int32)
        idx[:n_keep] = np.flatnonzero(keep)
        pos = np.full(n, n_keep, dtype=np.int32)
        pos[keep] = np.arange(n_keep, dtype=np.int32)
        return (mx.array(self._t_np[idx], dtype=self.dtype),
                mx.array(pos))

    def _model_eval(self, params, uv, grad=True) -> mx.array:
        """_model_eval_set under the large_occultors flag of params.rp."""
        self._large = self._large_flag(
            params.rp, params.tidal_q if self._tidal else getattr(params, "f", None),
            getattr(params, "ring_out", None), params.ecc)
        with large_occultors(self._large):
            return self._model_eval_set(params, uv, grad)

    def _model_eval_set(self, params, uv, grad=True) -> mx.array:
        """One parameter set -> flux, through the compiled graphs. The one
        path behind light_curve and light_curve_mx; ``grad=False`` (from
        light_curve, whose numpy result no gradient can reach) lets a route
        pick the faster forward over the faster gradient.

        A field holding an mx.array stays in the graph (gradients flow); a
        Python number is folded on the host in fp64 and cast once, so with
        all-Python fields the arguments -- b = a cos i, (k, h) =
        sqrt(e) (cos w, sin w) -- are formed exactly as they always were.

        Routing follows ``ecc``: a Python 0 takes the circular graph, a
        Python e > 0 the (k, h) graph (smooth in w for fixed e), an
        mx.array the (e, w) graph, which alone is exact in d/de at e = 0
        (anchored.anchor_constants_ew) and never uses the fused *model*
        kernel (its photometry still takes the z-input kernel on an fp32
        GPU model).
        """
        dt = self.dtype

        def is_arr(x):
            return isinstance(x, mx.array)

        # Shapes first, once, before any routing: every per-set field is
        # one number (``uv`` is u already normalised by _check_law). A
        # route that never reads a field (w on a circular orbit) still
        # rejects a bad one.
        for name in self._batch_keys:
            x = getattr(params, name)
            if is_arr(x):
                _need_scalar(x, name)

        def cast(x):
            if is_arr(x):
                if x.dtype == dt:
                    return x
                with mx.stream(mx.cpu):   # an fp64 value may not touch Metal
                    return x.astype(dt)
            if isinstance(x, np.ndarray):          # a host u vector
                return mx.array(x, dtype=dt)
            if isinstance(x, list):                # mixed u: entry by entry
                return mx.stack([cast(y) for y in x])
            return mx.array(float(x), dtype=dt)

        def rad(x):                       # degrees -> radians
            if is_arr(x):
                return cast(x) * (math.pi / 180.0)
            return cast(math.radians(float(x)))   # on the host, in fp64

        self._require(lambda k: getattr(params, k), self._required_fields())
        self._refold(params.t0, params.per)
        if self._mooned:
            return self._moon_eval(params, uv, cast, rad, is_arr)
        if self._spotted:
            return self._spot_eval(params, uv, cast, rad, is_arr)
        if self._ringed:
            return self._ring_eval(params, uv, cast, rad, is_arr)
        if self._oblate:
            return self._oblate_eval(params, uv, cast, rad, is_arr)

        t0_off, per, a, rp, ci, ci_py, gmask = self._prep(params, cast, rad,
                                                          is_arr)
        fp = cast(0.0 if params.fp is None else params.fp)
        if self._n_vec:
            ld = (cast(uv),)
        else:
            ld = _ld_coeffs(params, conv=cast, u=uv)

        route = self._ecc_route(params, cast, rad, is_arr)
        view = self._event_view(params)
        t = self._t_mx if view is None else view[0]
        # folded (_set_fold): per - per_b, or None where it is 0 (or the
        # model is unfolded); a float64 model, the one with a view, never folds
        off = None if self._fold is None else self._fold_offset(params.per, is_arr)
        graph_first = route[0] == "circ" and not grad and self._circ_graph_faster()
        if route[0] != "ew" and self._tau_kernels() and not graph_first:
            head = (t, t0_off, per, a)
            last = (fp,) if self.transittype == "secondary" else ld
            if route[0] == "circ":
                b = (a * ci if is_arr(params.a) or is_arr(params.inc)
                     else cast(float(params.a) * ci_py))
                f = self._shifted(self._sph_tau_fn("circ"), off)(*head, b, rp, *last)
            else:
                _, k, h, ev, sq = route
                b = contact_geometry(a, cast(ev), h * sq, ci)[1]  # e sin w = h sqrt(e)
                f = self._shifted(self._sph_tau_fn("kh"), off)(*head, b, rp, *last,
                                                               k, h)
            return self._apply_masks(f, gmask)
        if self._fold is not None and route[0] != "ew" and self._model_kernel():
            # the model kernel folds natively: (d, k) and per - per_b
            t, per = self._xdat, (mx.zeros((), dtype=dt) if off is None else off)
            off = None
        if route[0] == "ew":
            _, e, wr, emask = route
            f = self._shifted(self._get_compiled(False, ew=True), off)(
                t, t0_off, per, a, e, wr, ci, rp, *ld, fp)
        elif route[0] == "circ":                      # w is irrelevant
            emask = None
            b = (a * ci if is_arr(params.a) or is_arr(params.inc)
                 else cast(float(params.a) * ci_py))
            f = self._shifted(self._get_compiled(True), off)(
                t, t0_off, per, a, b, rp, *ld, fp)
        else:
            _, k, h, _, _ = route
            emask = None
            f = self._shifted(self._get_compiled(False), off)(
                t, t0_off, per, a, k, h, ci, rp, *ld, fp)
        if view is not None:
            f = f[view[1]]
        return self._apply_masks(f, emask, gmask)

    # -- parameter preparation shared by the spherical and oblate paths ---

    def _prep(self, params, cast, rad, is_arr):
        """(t0_off, per, a, rp, cos i, cos i as a Python float or None,
        geometry mask or None). Python fields fold on the host in fp64 and
        cast once; mx.array fields stay in the graph. Readable geometry
        is validated (_check_geometry); traced fields get a NaN mask.
        t0_off is t0 - t_ref less a whole number of periods (__init__)."""
        dt = self.dtype
        traced = _check_geometry(params, self._geom_rules)
        t0, per_in = params.t0, params.per
        n = self._n_fold
        if self._t_ref != 0.0 and not (is_arr(t0) or is_arr(per_in)):
            n = round((float(t0) - self._t_ref) / float(per_in))
        if is_arr(t0) or (n and is_arr(per_in)):
            # the reference-time subtraction and the fold in fp64, then
            # the model dtype
            with mx.stream(mx.cpu):
                d = (t0.astype(mx.float64) if is_arr(t0) else t0) - self._t_ref
                if n:
                    d = d - n * (per_in.astype(mx.float64) if is_arr(per_in)
                                 else float(per_in))
                t0_off = d.astype(dt)
        elif n:
            t0_off = cast((t0 - self._t_ref) - n * per_in)
        else:
            t0_off = cast(t0 - self._t_ref)
        inc = params.inc
        if is_arr(inc):
            ci, ci_py = sincos(rad(inc))[1], None   # fp64-accurate (MLX's cos is not)
        else:
            ci_py = math.cos(math.radians(float(inc)))
            ci = cast(ci_py)
        per, a, rp = cast(params.per), cast(params.a), cast(params.rp)
        vals = {"rp": rp, "a": a, "per": per}
        for name in ("prot", "t0", "inc", "w", "fp"):
            if name in traced:
                vals[name] = cast(getattr(params, name))
        gmask = _geometry_mask(traced, vals, dt) if traced else None
        return t0_off, per, a, rp, ci, ci_py, gmask

    def _ecc_route(self, params, cast, rad, is_arr):
        """How the orbit enters the graph, validated:
          ("ew", e, w [rad], NaN mask or None)  an mx.array ecc: (e, w),
              exact in d/de at e = 0 (anchored.anchor_constants_ew);
          ("circ",)                              a Python e = 0;
          ("kh", k, h, e, sqrt(e))               a Python e > 0: (k, h) =
              sqrt(e) (cos w, sin w), smooth in w for fixed e.
        An array e is checked when readable; traced it cannot be, and an
        out-of-range value makes the output (and gradients) NaN instead --
        validated as the value the GRAPH sees (an fp64 e just below 1 can
        round to 1 in fp32)."""
        ecc, w = params.ecc, params.w
        if is_arr(ecc):
            e = cast(ecc)
            ev = _scalar_value(e)
            if ev is not None:
                _check_ecc(ev, self._from_b)
                return "ew", e, rad(w), None
            ok = _ecc_ok(e, self._from_b)
            return "ew", e, rad(w), mx.where(ok, 1.0, float("nan")).astype(
                self.dtype)
        ev = float(ecc)
        _check_ecc(ev, self._from_b)
        if ev == 0.0:
            return ("circ",)
        sq = math.sqrt(ev)
        if is_arr(w):
            sw, cw = sincos(rad(w))
            k, h = sq * cw, sq * sw
        else:
            wr = math.radians(float(w))
            k, h = cast(sq * math.cos(wr)), cast(sq * math.sin(wr))
        return "kh", k, h, ev, sq

    @staticmethod
    def _apply_masks(f, *masks):
        for m in masks:
            if m is not None:
                f = f * m
        return f

    # -- spherical planets on the sampler API's kernels ----------------------
    #
    # The oblate route's structure for a spherical planet: time since each
    # point's own mid-transit, then the fused tau kernel that
    # flux_dev_from_tau runs, so the orbit, the contact rule and the
    # photometry are one pass (supersampling stays this model's own grid and
    # average). It serves what the model kernel does not: a secondary
    # eclipse, a hybrid law, and the quadratic law (with the uniform and
    # linear ones) under the contact rule. Only where those kernels run --
    # an fp32 GPU model with use_metal -- and on the circular and (k, h)
    # orbits; an array ecc's (e, w) graph, fp64, the CPU stream and
    # use_metal=False keep the graphs above, bit for bit. The polynomial law
    # has no kernel and keeps its graph everywhere.

    def _tau_kernels(self) -> bool:
        """Does this call take the tau kernels (_sph_tau_fn)? Where a kernel
        can run here (_kernel_usable): a secondary eclipse, a hybrid law,
        or the quadratic family under the contact rule. The caller rules
        out the (e, w) orbit, and the oblate, ringed and spotted models
        never get here."""
        if not self._kernel_usable():
            return False
        if self.transittype == "secondary" or self._hlaw is not None:
            return True
        return self.integration == "contact" and self.limb_dark != "polynomial"

    def _sph_tau_fn(self, orbit: str):
        """The compiled spherical model on the tau kernels: (tt, t0, per,
        a, b, rp, *last[, k, h]) -> flux, with ``b`` the impact parameter at
        conjunction and ``orbit`` "circ" or "kh". (m,) times with scalar
        parameters, or (1, m) times with (n, 1) columns for light_curves.
        ``last``, by model:

        * a secondary eclipse, (fp,): 1 + fp (1 + the visible fraction's
          deviation), on the eclipse kernel (metal_eclipse), whatever the
          law;
        * a hybrid law, (u,): the hybrid tau kernel (metal_hybrid);
        * the quadratic family, (u1, u2): the quadratic tau kernel (metal).

        Under the contact rule the kernel integrates each exposure with this
        model's n_gl."""
        key = ("sph-tau", orbit)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        from .metal import _INT_CONTACT, _INT_NONE
        contact = self.integration == "contact"
        mode = _INT_CONTACT if contact else _INT_NONE
        exp_time = self.exp_time if contact else 0.0
        n_gl = self.n_gl
        if self.transittype == "secondary":
            from .eclipse import eclipse_dev_from_tau

            def dev(tau, per, a, b, rp, last, k, h):
                return eclipse_dev_from_tau(tau, per, a, b, rp, last[0], k=k, h=h,
                                            exp_time=exp_time, mode=mode, n_gl=n_gl)
        elif self._hlaw is not None:
            from .metal_hybrid import flux_dev_from_tau_hybrid
            law = self._hlaw

            def dev(tau, per, a, b, rp, last, k, h):
                return flux_dev_from_tau_hybrid(tau, per, a, b, rp, law, last[0],
                                                exp_time, mode, n_gl, 1, k=k, h=h)
        else:
            from .metal import _flux_dev_from_tau_impl

            def dev(tau, per, a, b, rp, last, k, h):
                return _flux_dev_from_tau_impl(tau, per, a, b, rp, *last, exp_time,
                                               mode, n_gl, 1, False, k, h)

        def flux(tt, t0, per, a, b, rp, last, k=None, h=None):
            tau = tt - t0
            tau = tau - per * mx.round(tau / per)
            return 1.0 + dev(tau, per, a, b, rp, last, k, h)
        if orbit == "circ":
            def raw(tt, t0, per, a, b, rp, *last):
                return flux(tt, t0, per, a, b, rp, last)
        else:
            def raw(tt, t0, per, a, b, rp, *rest):
                return flux(tt, t0, per, a, b, rp, rest[:-2], *rest[-2:])
        fn = self._compiled[key] = mx.compile(raw)
        return fn

    # A circular hybrid transit without the contact rule has an orbit cheap
    # enough that the graph (the orbit in MLX, then the z-input kernel)
    # computes the flux about 20% faster than the tau kernel at 10^6-10^7
    # points, while the tau kernel's value and gradient are 1.5-2 times
    # faster than the graph's. So light_curve, which no gradient can reach,
    # takes the graph there, and light_curve_mx and light_curves the kernel.

    def _circ_graph_faster(self) -> bool:
        return (self._hlaw is not None and self.transittype == "primary"
                and self.integration != "contact")

    # -- oblate planets ------------------------------------------------------
    #
    # One route for every surface: time since each point's own mid-transit,
    # then metal.flux_dev_from_tau(f=, theta=) -- the oblate Metal kernels
    # on an fp32 GPU model, the exact graph otherwise -- with this model's
    # exposure rule (supersampling stays this model's own grid and
    # average). The spherical graphs above are untouched.

    def _oblate_fn(self, orbit: str):
        """The compiled oblate model. ``orbit``: "circ"; "kh", (k, h) =
        sqrt(e) (cos w, sin w) from a Python ecc; "ew", (e, w [rad]) for an
        array ecc -- exact in d/de at e = 0, as _model_eval's (e, w) graph
        (oblate_tau._orbit_consts; its kernels keep every eccentric slot).
        The kernel/graph decision is flux_dev_from_tau_oblate's, inside the
        trace (mx.compile keeps one per stream), with this model's
        use_metal."""
        key = ("oblate", orbit)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        from . import oblate_tau
        from .metal import _INT_CONTACT, _INT_NONE
        from .oblate_tau import flux_dev_from_tau_oblate
        contact = self.integration == "contact"
        mode = _INT_CONTACT if contact else _INT_NONE
        exp_time = self.exp_time if contact else 0.0
        law, n_gl, use_metal = self._hlaw, self.n_gl, self.use_metal
        tidal = self._tidal

        def flux(tt, t0, per, a, b, rp, f, th, uv, k=None, h=None, mu=None,
                 blocks=False):
            tau = tt - t0
            tau = tau - per * mx.round(tau / per)
            return 1.0 + flux_dev_from_tau_oblate(
                tau, per, a, b, rp, f, th, law, uv, exp_time, mode, n_gl, 1,
                k=k, h=h, ew=orbit == "ew", use_metal=use_metal,
                compile_blocks=blocks, tidal=tidal, mass_ratio=mu)
        # a locked planet's mass ratio comes last, in *mu
        if orbit == "circ":
            def raw(tt, t0, per, a, b, rp, f, th, uv, *mu, blocks=False):
                return flux(tt, t0, per, a, b, rp, f, th, uv, None, None, *mu,
                            blocks=blocks)
        else:
            def raw(tt, t0, per, a, b, rp, f, th, uv, k, h, *mu, blocks=False):
                return flux(tt, t0, per, a, b, rp, f, th, uv, k, h, *mu,
                            blocks=blocks)
        # An fp32 model with use_metal=False runs the oblate *graph* on the
        # GPU, and that graph is too large for one fused Metal primitive:
        # MLX's compile exhausts the kernel's argument buffers and aborts
        # the process. So that one configuration runs uncompiled (the
        # kernels, and every graph on the CPU stream, compile normally).
        if self.dtype == mx.float32 and not use_metal:
            fn = raw
        else:
            whole = mx.compile(raw)
            large = bool(self._large)
            # compiled, the kinks cannot be read: as many splits as an
            # outline beyond the two-crossing domain may need
            nodes = oblate_tau._nodes_per_time(
                exp_time, mode, n_gl, 1,
                oblate_tau._K_LARGE if large else oblate_tau._K_SPLIT)

            def fn(tt, t0, *rest):
                # The graph (fp64) runs in blocks of _OBLATE_BLOCK points
                # (_LARGE_BLOCK for the general form)
                # (oblate_tau._in_blocks); compiling a blocked call whole
                # traces every block, so a call larger than one block runs
                # uncompiled around a compiled block instead.
                n = max([x.shape[0] for x in (tt, t0, *rest[:6])
                         if x.ndim == 2] or [1])
                block = (oblate_tau._LARGE_BLOCK if large
                         else oblate_tau._OBLATE_BLOCK)
                if (self.dtype == mx.float64 and n * tt.shape[-1] * nodes
                        > block):
                    return raw(tt, t0, *rest, blocks=True)
                return whole(tt, t0, *rest)
        self._compiled[key] = fn
        return fn

    def _oblate_eclipse_fn(self, orbit: str):
        """The compiled oblate secondary eclipse, 1 + fp (1 + the visible
        fraction's deviation): oblate_tau's eclipse_dev_from_tau_oblate
        (the Metal kernel on an fp32 GPU model with use_metal, the graph
        otherwise), on this model's own grid; ``orbit``
        as _oblate_fn's, the argument after theta fp instead of the
        weights."""
        key = ("oblate-eclipse", orbit)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        from . import oblate_tau
        from .metal import _INT_CONTACT, _INT_NONE
        use_metal = self.use_metal
        contact = self.integration == "contact"
        mode = _INT_CONTACT if contact else _INT_NONE
        exp_time = self.exp_time if contact else 0.0
        n_gl = self.n_gl

        def raw(tt, t0, per, a, b, rp, f, th, fp, k=None, h=None,
                blocks=False):
            tau = tt - t0
            tau = tau - per * mx.round(tau / per)
            return 1.0 + fp * (1.0 + oblate_tau.eclipse_dev_from_tau_oblate(
                tau, per, a, b, rp, f, th, k=k, h=h, ew=orbit == "ew",
                compile_blocks=blocks, use_metal=use_metal,
                exp_time=exp_time, mode=mode, n_gl=n_gl))
        whole = mx.compile(raw)
        large = bool(self._large)
        # a large outline's exposures split at all its kinks (oblate_tau._K_LARGE)
        nodes = ((oblate_tau._K_LARGE if large else oblate_tau._K_SPLIT) + 1) * n_gl \
            if contact else 1

        def fn(tt, t0, *rest):
            # as _oblate_fn's: a call larger than one block runs uncompiled
            # around a compiled block
            n = max([x.shape[0] for x in (tt, t0, *rest[:6])
                     if x.ndim == 2] or [1])
            block = (oblate_tau._LARGE_BLOCK if large
                     else oblate_tau._OBLATE_BLOCK)
            if n * tt.shape[-1] * nodes > block:
                return raw(tt, t0, *rest, blocks=True)
            return whole(tt, t0, *rest)
        self._compiled[key] = fn
        return fn

    def _oblate_eval(self, params, uv, cast, rad, is_arr):
        """light_curve / light_curve_mx for an oblate model: _model_eval's
        parameter preparation and ecc routing, b the impact parameter at
        conjunction from exposure.contact_geometry."""
        from .oblate import _check_domain
        from .oblate_tau import _check_tidal_domain
        if self._tidal:
            host = (params.rp, params.tidal_q, params.a, params.inc,
                    params.ecc, params.mass_ratio)
            if not any(is_arr(v) for v in host):
                # an array ecc is the eccentric path at any value
                ev = float(params.ecc)
                _check_tidal_domain(
                    params.rp, params.tidal_q, params.a,
                    np.cos(np.radians(float(params.inc))),
                    ev if ev > 0.0 else None, params.mass_ratio,
                    large=self._large is True)
        else:
            _check_domain(0.0 if self._large else params.rp, params.f)
        t0_off, per, a, rp, ci, ci_py, gmask = self._prep(params, cast, rad,
                                                          is_arr)
        f = cast(params.tidal_q if self._tidal else params.f)
        th = rad(0.0 if params.theta is None else params.theta)
        view = self._event_view(params)
        head = (self._dev_times(params.per, is_arr) if view is None else view[0],
                t0_off, per, a)
        mu = ()
        if self._tidal:
            mu = (cast(0.0 if params.mass_ratio is None else params.mass_ratio),)
        if self.transittype == "secondary":
            model, last = self._oblate_eclipse_fn, cast(params.fp)
        else:
            model, last = self._oblate_fn, cast(uv)
        route = self._ecc_route(params, cast, rad, is_arr)
        if route[0] == "ew":
            _, e, wr, emask = route
            b = contact_geometry(a, e, e * sincos(wr)[0], ci)[1]
            out = model("ew")(*head, b, rp, f, th, last, e, wr, *mu)
        elif route[0] == "circ":
            emask = None
            b = (a * ci if is_arr(params.a) or is_arr(params.inc)
                 else cast(float(params.a) * ci_py))
            out = model("circ")(*head, b, rp, f, th, last, *mu)
        else:
            _, k, h, ev, sq = route
            emask = None
            b = contact_geometry(a, cast(ev), h * sq, ci)[1]   # e sin w = h sqrt(e)
            out = model("kh")(*head, b, rp, f, th, last, k, h, *mu)
        if view is not None:
            out = out[view[1]]
        return self._apply_masks(out, emask, gmask)

    # -- ringed planets -------------------------------------------------------
    #
    # The oblate route's structure, with rings_tau's graph: time since each
    # point's own mid-transit, then metal.flux_dev_from_tau(ring_in=, ...).
    # An fp32 GPU model takes the ring Metal kernels (metal_rings); fp64 and
    # use_metal=False the graph -- not compiled whole: MLX 0.32's mx.compile
    # fails on it (an internal "unordered_map::at" error once the orbit and
    # the ring's columns are in one graph). On the CPU the columns alone
    # run compiled (rings._shape_cols_compiled), and the graph is built in
    # blocks of a bounded number of points (oblate_tau._in_blocks).

    def _ring_fn(self, orbit: str):
        """The ringed-planet model (not compiled whole: see above);
        ``orbit`` as _oblate_fn's."""
        key = ("ring", orbit)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        from .metal import _INT_CONTACT, _INT_NONE
        from .rings_tau import flux_dev_from_tau_ring
        contact = self.integration == "contact"
        mode = _INT_CONTACT if contact else _INT_NONE
        exp_time = self.exp_time if contact else 0.0
        law, n_gl, use_metal = self._hlaw, self.n_gl, self.use_metal

        def flux(tt, t0, per, a, b, rp, f, th, ri, ro, rf, rt, uv, k=None, h=None):
            tau = tt - t0
            tau = tau - per * mx.round(tau / per)
            return 1.0 + flux_dev_from_tau_ring(
                tau, per, a, b, rp, f, th, ri, ro, rf, rt, law, uv, exp_time,
                mode, n_gl, 1, k=k, h=h, ew=orbit == "ew", use_metal=use_metal)
        if orbit == "circ":
            def raw(tt, t0, per, a, b, rp, f, th, ri, ro, rf, rt, uv):
                return flux(tt, t0, per, a, b, rp, f, th, ri, ro, rf, rt, uv)
        else:
            def raw(tt, t0, per, a, b, rp, f, th, ri, ro, rf, rt, uv, k, h):
                return flux(tt, t0, per, a, b, rp, f, th, ri, ro, rf, rt, uv, k, h)
        self._compiled[key] = raw
        return raw

    def _ring_eval(self, params, uv, cast, rad, is_arr):
        """light_curve / light_curve_mx for a ringed model, as _oblate_eval."""
        from .rings import _check_ring
        f = 0.0 if params.f is None else params.f
        tau = math.inf if params.ring_tau is None else params.ring_tau
        _check_ring(f, params.ring_in, params.ring_out, params.ring_f, tau)
        t0_off, per, a, rp, ci, ci_py, gmask = self._prep(params, cast, rad,
                                                          is_arr)
        ring = (cast(f), rad(0.0 if params.theta is None else params.theta),
                cast(params.ring_in), cast(params.ring_out),
                cast(params.ring_f), cast(tau))
        view = self._event_view(params)
        head = (self._dev_times(params.per, is_arr) if view is None else view[0],
                t0_off, per, a)
        route = self._ecc_route(params, cast, rad, is_arr)
        if route[0] == "ew":
            _, e, wr, emask = route
            b = contact_geometry(a, e, e * sincos(wr)[0], ci)[1]
            out = self._ring_fn("ew")(*head, b, rp, *ring, cast(uv), e, wr)
        elif route[0] == "circ":
            emask = None
            b = (a * ci if is_arr(params.a) or is_arr(params.inc)
                 else cast(float(params.a) * ci_py))
            out = self._ring_fn("circ")(*head, b, rp, *ring, cast(uv))
        else:
            _, k, h, ev, sq = route
            emask = None
            b = contact_geometry(a, cast(ev), h * sq, ci)[1]
            out = self._ring_fn("kh")(*head, b, rp, *ring, cast(uv), k, h)
        if view is not None:
            out = out[view[1]]
        return self._apply_masks(out, emask, gmask)

    # -- spotted stars ---------------------------------------------------------
    #
    # The ring route's structure, with spots_tau's graph, which takes the
    # absolute times as well (the star turns): the planet sees the time
    # since each point's own mid-transit, the spots the time since their
    # epoch. Not compiled whole (as the ring graph); the graph is built in
    # blocks of a bounded number of points (oblate_tau._in_blocks).

    def _spot_fn(self, orbit: str):
        """The spotted-star model; ``orbit`` as _oblate_fn's."""
        key = ("spots", orbit)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        from .spots_tau import flux_dev_spots_t
        law, n_gl, use_metal = self._hlaw, self.n_gl, self.use_metal
        exp_time = self.exp_time if self.integration == "contact" else 0.0

        def raw(tt, t0, ep, per, a, b, rp, prot, istar, lam, sp, uv, k=None, h=None):
            return 1.0 + flux_dev_spots_t(tt, t0, ep, per, a, b, rp, prot, istar, lam,
                                          sp, law, uv, k=k, h=h, ew=orbit == "ew",
                                          exp_time=exp_time, n_gl=n_gl,
                                          use_metal=use_metal)
        self._compiled[key] = raw
        return raw

    def _spot_array(self, spots, cast):
        """params.spots -> (..., K, 4) in the model dtype, angles in
        radians; host values validated."""
        from .spots_tau import _check_spots
        shape = _spot_shape(spots)
        if shape[-2] != self._n_spots:
            raise ValueError(f"the number of spots changed since model "
                             f"construction ({self._n_spots} -> {shape[-2]}); "
                             f"build a new TransitModel")
        scale = np.array([math.pi / 180.0] * 3 + [1.0])
        if isinstance(spots, mx.array):
            return cast(spots) * mx.array(scale, dtype=self.dtype)
        s = np.asarray(spots, dtype=np.float64) * scale
        _check_spots(s)
        return mx.array(s, dtype=self.dtype)

    def _spot_eval(self, params, uv, cast, rad, is_arr):
        """light_curve / light_curve_mx for a spotted star, as _ring_eval."""
        if len(_spot_shape(params.spots)) != 2:
            raise ValueError("params.spots must be (K, 4) for one light "
                             "curve; (n_sets, K, 4) is for light_curves")
        t0_off, per, a, rp, ci, ci_py, gmask = self._prep(params, cast, rad,
                                                          is_arr)
        # the spots' epoch (None: t0) is never folded: the star turns
        # with prot, not per
        ep = params.t0 if params.spot_epoch is None else params.spot_epoch
        if is_arr(ep):
            with mx.stream(mx.cpu):
                ep_off = (ep.astype(mx.float64) - self._t_ref).astype(self.dtype)
        else:
            ep_off = cast(ep - self._t_ref)
        star = (cast(params.prot), rad(90.0 if params.istar is None else params.istar),
                rad(0.0 if params.lam is None else params.lam),
                self._spot_array(params.spots, cast))
        head = (self._t_mx, t0_off, ep_off, per, a)
        route = self._ecc_route(params, cast, rad, is_arr)
        if route[0] == "ew":
            _, e, wr, emask = route
            b = contact_geometry(a, e, e * sincos(wr)[0], ci)[1]
            out = self._spot_fn("ew")(*head, b, rp, *star, cast(uv), e, wr)
        elif route[0] == "circ":
            emask = None
            b = (a * ci if is_arr(params.a) or is_arr(params.inc)
                 else cast(float(params.a) * ci_py))
            out = self._spot_fn("circ")(*head, b, rp, *star, cast(uv))
        else:
            _, k, h, ev, sq = route
            emask = None
            b = contact_geometry(a, cast(ev), h * sq, ci)[1]
            out = self._spot_fn("kh")(*head, b, rp, *star, cast(uv), k, h)
        return self._apply_masks(out, emask, gmask)

    # -- a planet with a moon --------------------------------------------------
    #
    # moons_tau's route, eager: the residual times, orbit numbers and the
    # moon's turns are host float64 arrays against references taken when the
    # model was built (_moon_setup), so float32 holds the moon's phase however
    # far the data lie from t0. Supersampling is the time grid's, as on every
    # route; the contact rule is moons_tau's own, split at the kinks it finds
    # in each exposure.

    def _moon_eval(self, params, uv, cast, rad, is_arr):
        """light_curve / light_curve_mx for a planet with a moon."""
        from .moons import _check_moon_orbit, anchored_constants, check_moon, moon_orbit
        from .moons_tau import flux_dev_moon_t, sample_count
        dt = self.dtype
        traced = _check_geometry(params, self._geom_rules)
        t0r, perr, mperr, d_np, k_np, turns = self._moon_ref

        def get(name, default):
            x = getattr(params, name)
            return default if x is None else x

        def off(x, ref):
            if is_arr(x):
                with mx.stream(mx.cpu):
                    return (x.astype(mx.float64) - ref).astype(dt)
            return cast(float(x) - ref)

        def host(x):
            return _scalar_value(x) if is_arr(x) else float(x)

        def num(x):                 # an orbit element, cast unless a Python 0
            return cast(x) if is_arr(x) else float(x)
        hv = {n: host(get(n, 0.0)) for n in ("rp", "a", "per", "ecc", "moon_r", "moon_a",
                                            "moon_q", "moon_ecc", "moon_per")}
        if hv["ecc"] is not None:
            _check_ecc(hv["ecc"], False)
        angles = [x for x in (host(get(n, params.inc if n == "moon_inc" else 0.0))
                              for n in ("moon_inc", "moon_node", "moon_phase", "moon_w"))
                  if x is not None]
        _check_moon_orbit(1.0 if hv["moon_per"] is None else hv["moon_per"], angles)
        if None not in (hv["moon_r"], hv["moon_a"], hv["moon_q"], hv["moon_ecc"]):
            check_moon(hv["moon_r"], hv["moon_a"], hv["moon_q"], hv["moon_ecc"])
        rp, per, a = cast(params.rp), cast(params.per), cast(params.a)
        P = dict(t0_off=off(params.t0, t0r), p_off=off(params.per, perr), per=per, a=a,
                 inc=rad(params.inc), rp=rp, rs=rp * cast(params.moon_r),
                 a_ps=rp * cast(params.moon_a), q=cast(get("moon_q", 0.0)),
                 m_off=off(params.moon_per, mperr), moon_inc=rad(get("moon_inc", params.inc)),
                 node=rad(get("moon_node", 0.0)), phase=rad(get("moon_phase", 0.0)),
                 ecc=anchored_constants(num(params.ecc), rad(params.w), dt),
                 orbit=moon_orbit(num(get("moon_ecc", 0.0)), rad(get("moon_w", 0.0)), dt),
                 per_ref=perr, mper_ref=mperr)
        known = None not in hv.values()
        e = hv["ecc"] if known else 0.0
        P["speed"] = (_TWO_PI_ * hv["a"] / hv["per"] * math.sqrt((1.0 + e) / (1.0 - e))
                      if known else math.inf)
        P["moon_e"] = hv["moon_ecc"]
        if self._hlaw is not None:
            kind = ("hybrid", self._hlaw, cast(uv))
        else:
            kind = ("quad",) + tuple(_ld_coeffs(params, conv=cast, u=uv))
        exp_time, n_sample = 0.0, None
        if self.integration == "contact":
            exp_time = self.exp_time
            if known:
                n_sample = sample_count(exp_time, hv["a"], hv["per"], hv["rp"],
                                        hv["rp"] * hv["moon_a"], hv["moon_per"],
                                        hv["rp"] * hv["moon_r"], e, hv["moon_ecc"])
        large = True if hv["rp"] is None else hv["rp"] > 1.0
        f = 1.0 + flux_dev_moon_t(d_np, k_np, turns, P, kind, large, exp_time,
                                  self.n_gl, n_sample)
        vals = {"rp": rp, "a": a, "per": per}
        for name in ("t0", "inc", "w"):
            if name in traced:
                vals[name] = cast(getattr(params, name))
        gmask = _geometry_mask(traced, vals, dt) if traced else None
        return self._apply_masks(f, gmask)

    def _moon_curves(self, cols, u_np):
        """light_curves for a planet with a moon: _moon_eval's route with
        (n_sets,) columns, every set in one pass (moons_tau's lanes)."""
        from .moons import anchored_constants, check_moon, moon_orbit
        from .moons_tau import flux_dev_moon_t, sample_count
        dt = self.dtype
        t0r, perr, mperr, d_np, k_np, turns = self._moon_ref
        check_moon(cols["moon_r"], cols["moon_a"], cols["moon_q"], cols["moon_ecc"],
                   cols["moon_per"], [cols[k] for k in ("moon_inc", "moon_node",
                                                        "moon_phase", "moon_w")])
        n = cols["t0"].size

        def c(x):
            return mx.array(np.asarray(x, np.float64), dtype=dt)
        rad = lambda name: c(np.radians(cols[name]))
        rp_np = cols["rp"]
        P = dict(t0_off=c(cols["t0"] - t0r), p_off=c(cols["per"] - perr),
                 per=c(cols["per"]), a=c(cols["a"]), inc=rad("inc"), rp=c(rp_np),
                 rs=c(rp_np * cols["moon_r"]), a_ps=c(rp_np * cols["moon_a"]),
                 q=c(cols["moon_q"]), m_off=c(cols["moon_per"] - mperr),
                 moon_inc=rad("moon_inc"), node=rad("moon_node"), phase=rad("moon_phase"),
                 ecc=anchored_constants(c(cols["ecc"]), rad("w"), dt),
                 orbit=moon_orbit(c(cols["moon_ecc"]), rad("moon_w"), dt),
                 per_ref=perr, mper_ref=mperr)
        e = cols["ecc"]
        P["speed"] = float(np.max(_TWO_PI_ * cols["a"] / cols["per"]
                                  * np.sqrt((1.0 + e) / (1.0 - e))))
        P["moon_e"] = np.asarray(cols["moon_ecc"], np.float64)
        if self._hlaw is not None:
            kind = ("hybrid", self._hlaw, c(u_np))
        else:
            kind = ("quad",) + tuple(c(v) for v in _ld_coeffs_batch(self.limb_dark, u_np))
        exp_time, n_sample = 0.0, None
        if self.integration == "contact":
            exp_time = self.exp_time
            n_sample = max(sample_count(exp_time, cols["a"][i], cols["per"][i], rp_np[i],
                                        rp_np[i] * cols["moon_a"][i], cols["moon_per"][i],
                                        rp_np[i] * cols["moon_r"][i], e[i],
                                        cols["moon_ecc"][i]) for i in range(n))
        return 1.0 + flux_dev_moon_t(d_np, k_np, turns, P, kind, bool(np.any(rp_np > 1.0)),
                                     exp_time, self.n_gl, n_sample, n_sets=n)

    def _check_shape_kind(self, params):
        """Oblate or spherical, ringed or not, is fixed per model (separate
        graphs)."""
        if _is_tidal(params) != self._tidal:
            raise ValueError("params.tidal_q changed between None and a value "
                             "since model construction; build a new "
                             "TransitModel")
        if _is_oblate(params) != (self._oblate and not self._tidal):
            raise ValueError("params.f changed between None and a value since "
                             "model construction; build a new TransitModel")
        if _is_ringed(params) != self._ringed:
            raise ValueError("params.ring_in changed between None and a value "
                             "since model construction; build a new "
                             "TransitModel")
        if _is_spotted(params) != self._spotted:
            raise ValueError("params.spots changed between None and a value "
                             "since model construction; build a new "
                             "TransitModel")
        if _is_mooned(params) != self._mooned:
            raise ValueError("params.moon_r changed between None and a value "
                             "since model construction; build a new "
                             "TransitModel")

    # -- batman-compatible surface ----------------------------------------

    def _check_law(self, params, sets=False):
        """The limb-darkening law AND its order are fixed per model: the
        order is baked into the compiled graph (and into the g_n affine
        map), so a changed count would be silently truncated by the zip in
        flux_dev_poly rather than raising. Returns the normalised u
        (_u_vector: shape judged before the count), so each entry point
        normalises once and threads it through."""
        if self._hlaw is not None:
            # a hybrid law is the same law if it computes the same thing:
            # the name "hybrid2" and elome.HYBRID2 are one law; a name
            # the registry has since re-bound to another definition is not
            new = _hybrid_law(params.limb_dark)
            changed = new is None or new.definition != self._hlaw.definition
        else:
            changed = params.limb_dark != self.limb_dark
        if changed:
            raise ValueError(
                "limb-darkening law changed since model construction; "
                "build a new TransitModel")
        self._check_shape_kind(params)
        u = _u_vector(params.u, sets=sets)
        n_u = u.shape[-1] if sets else len(u)
        if self._n_vec and n_u != self._n_vec:
            raise ValueError(
                f"limb-darkening coefficient count changed since model "
                f"construction ({self._n_vec} -> {n_u}); build a new "
                f"TransitModel")
        return u

    # ------------------------------------------------------------------
    # batman's orbit helpers (its formulas, from the true anomaly at
    # transit, pi/2 - w, and at secondary eclipse, 3 pi/2 - w)
    # ------------------------------------------------------------------

    @staticmethod
    def _orbit_phase(params, position):
        """The mean anomaly at transit ("primary") or secondary eclipse, in
        turns (batman's ``_get_phase``)."""
        f = (0.5 if position == "primary" else 1.5) * math.pi - math.radians(params.w)
        e = 0.0 if params.ecc is None else float(params.ecc)
        E = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(0.5 * f))
        return (E - e * math.sin(E)) / _TWO_PI_

    def get_t_periastron(self, params):
        """The time of periastron passage, from ``params.t0`` (batman's)."""
        return params.t0 - params.per * self._orbit_phase(params, "primary")

    def get_t_secondary(self, params):
        """The time of the secondary eclipse's centre, from ``params.t0``
        (batman's). Light travel time is not included; see
        ``elome.occultation_offset`` and ``elome.light_travel_delay``."""
        return params.t0 + params.per * (self._orbit_phase(params, "secondary")
                                         - self._orbit_phase(params, "primary"))

    def get_t_conjunction(self, params):
        """The time of the transit's centre, from ``params.t_secondary``
        (batman's)."""
        return params.t_secondary + params.per * (self._orbit_phase(params, "primary")
                                                  - self._orbit_phase(params, "secondary"))

    def get_true_anomaly(self):
        """The true anomaly [radians] at each of the model's times -- each
        supersampled time with supersampling, as batman -- for the
        parameters it was built with."""
        p = self._params0
        e = 0.0 if p.ecc is None else float(p.ecc)
        t = self.t
        if self.supersample_factor > 1:
            off = np.linspace(-0.5 * self.exp_time, 0.5 * self.exp_time,
                              self.supersample_factor)
            t = (t[:, None] + off).ravel()
        t0 = p.t0 if p.t0 is not None else self.get_t_conjunction(p)
        tp = t0 - p.per * self._orbit_phase(p, "primary")
        M = np.mod(_TWO_PI_ * (t - tp) / p.per + math.pi, _TWO_PI_) - math.pi
        E = M + e * np.sin(M)
        for _ in range(50):
            dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            E = E - dE
            if np.max(np.abs(dE)) < 1e-15:
                break
        return 2.0 * np.arctan2(math.sqrt(1.0 + e) * np.sin(0.5 * E),
                                math.sqrt(1.0 - e) * np.cos(0.5 * E))

    def light_curve(self, params) -> np.ndarray:
        """Model flux at the times given at construction (numpy array)."""
        uv = self._check_law(params)
        if self._stream is not None:
            with mx.stream(self._stream):
                f = self._model_eval(params, uv, grad=False)
                out = np.array(f, dtype=np.float64)
        else:
            out = np.array(self._model_eval(params, uv, grad=False), dtype=np.float64)
        if (self.supersample_factor > 1
                and self.integration == "supersample"):
            out = out.reshape(self.t.size,
                              self.supersample_factor).mean(axis=1)
        return out

    # -- batched surface (the sampler-friendly one) ------------------------

    _BATCH_KEYS = ("t0", "per", "rp", "a", "inc", "ecc", "w", "fp")

    def _stack_params(self, params_seq):
        """(n_sets, ) arrays for each scalar parameter, plus (n_sets, N)
        limb-darkening coefficients. Accepts a sequence of TransitParams
        or one TransitParams whose attributes are already arrays."""
        if isinstance(params_seq, (list, tuple)):
            seq = list(params_seq)
            if not seq:
                raise ValueError("no parameter sets given")
            cols = {}
            for p in seq:
                self._require(lambda k: getattr(p, k), self._required_fields())
            for k in self._batch_keys:
                vals = [getattr(p, k) for p in seq]
                # only optional fields are None here: fp of a primary
                # transit, theta, f of a ringed planet, ring_tau (opaque)
                dflt = _BATCH_DEFAULTS.get(k, 0.0)
                if k in _SET_FALLBACK:
                    vals = [getattr(p, _SET_FALLBACK[k]) if v is None else v
                            for p, v in zip(seq, vals)]
                cols[k] = np.array([dflt if v is None else float(v)
                                    for v in vals], dtype=np.float64)
            if self._spotted:
                cols["spots"] = np.stack([np.asarray(p.spots, dtype=np.float64)
                                          for p in seq])
            rows = []
            for p in seq:
                # the same validation the single-set path performs: an
                # unchecked set returns a plausible but wrong curve, or a
                # silent NaN row that a sampler reads as -inf
                uv = self._check_law(p)
                _ld_coeffs(p, u=uv)
                rows.append([float(x) for x in uv])
            u = np.array(rows, dtype=np.float64).reshape(len(seq), -1)
            _check_ecc(cols["ecc"], self._from_b)
            _check_geometry_cols(cols, self._geom_rules)
            return cols, u
        p = params_seq                       # array-valued TransitParams
        self._require(lambda k: getattr(p, k), self._required_fields())
        u = self._check_law(p, sets=True)    # (1 or n_sets, N)
        # the coefficient count, as the sequence path's _ld_coeffs checks it
        # (a quadratic u of 3 entries was silently truncated, 1 entry gave
        # an opaque IndexError); vector laws are counted by _check_law
        _ld_coeffs(p, u=u[0])
        # any subset of the attributes may be arrays; the batch size is
        # the longest of them (scalars broadcast against it)
        sizes = set()
        for k in self._batch_keys:
            v = getattr(p, k)
            if v is None:
                continue
            sizes.add(np.atleast_1d(np.asarray(v, dtype=np.float64)).size)
        sizes.discard(1)
        if len(sizes) > 1:
            raise ValueError(f"inconsistent parameter-array lengths: "
                             f"{sorted(sizes)}")
        n = sizes.pop() if sizes else 1
        if self._spotted:
            sp = np.asarray(p.spots, dtype=np.float64)
            if sp.ndim == 3:
                if sp.shape[0] not in (1, n) and n != 1:
                    raise ValueError(f"inconsistent parameter-array lengths: "
                                     f"spots has {sp.shape[0]} sets, the "
                                     f"other fields {n}")
                n = max(n, sp.shape[0])
        cols = {}
        for k in self._batch_keys:
            v = getattr(p, k)
            if k in _SET_FALLBACK and v is None:
                v = getattr(p, _SET_FALLBACK[k])
            v = _BATCH_DEFAULTS.get(k, 0.0) if v is None else v
            cols[k] = np.broadcast_to(
                np.atleast_1d(np.asarray(v, dtype=np.float64)),
                (n,)).astype(np.float64)
        if self._spotted:
            cols["spots"] = np.broadcast_to(sp if sp.ndim == 3 else sp[None],
                                            (n,) + sp.shape[-2:])
        if u.shape[0] not in (1, n):
            raise ValueError(f"inconsistent parameter-array lengths: u has "
                             f"{u.shape[0]} sets, the other fields {n}")
        u = np.broadcast_to(u, (n, u.shape[1]))
        _check_ecc(cols["ecc"], self._from_b)
        _check_geometry_cols(cols, self._geom_rules)
        return cols, np.ascontiguousarray(u)

    def light_curves(self, params_seq) -> np.ndarray:
        """(n_sets, n_times) for MANY parameter sets in ONE batched call.

        ``light_curve`` is deliberately one-parameter-set-at-a-time, for
        batman parity — and calling it in a loop is the single worst thing
        a sampler can do here (a GPU dispatch costs ~0.2-0.7 ms whatever
        its size, so looping is two to three orders of magnitude slower
        than batching; see the sampler guide in the docs). This is the
        batched form: the same times, many parameter sets, one dispatch.

        ``params_seq`` is either a sequence of TransitParams or a single
        TransitParams whose scalar attributes are arrays of equal length.
        Mixed circular and eccentric sets are fine: the transit-anchored
        orbit degenerates exactly to the circular one at e = 0, so one
        code path serves both.

        For fitting with thousands of chains prefer ``elome.anvil``,
        which owns the likelihood and the float32 conditioning as well.
        """
        cols, u_np = self._stack_params(params_seq)
        n = cols["t0"].size
        dt = self.dtype
        if self._mooned:
            ctx = (mx.stream(self._stream) if self._stream is not None
                   else _nullcontext())
            with ctx:
                res = np.array(self._moon_curves(cols, u_np), dtype=np.float64)
            if (self.supersample_factor > 1
                    and self.integration == "supersample"):
                res = res.reshape(n, self.t.size,
                                  self.supersample_factor).mean(axis=2)
            return res

        def col(a):
            return mx.array(np.asarray(a, np.float64).reshape(n, 1), dtype=dt)

        stream = self._stream
        ctx = mx.stream(stream) if stream is not None else _nullcontext()
        self._large = self._large_flag(
            cols["rp"], cols["tidal_q"] if self._tidal else cols.get("f"),
            cols.get("ring_out"), cols["ecc"])
        view = None
        if self.dtype == mx.float64:
            view = self._view(cols["t0"], cols["per"], cols["a"], cols["inc"],
                              cols["ecc"], cols["w"], self._view_extent(
                                  cols["rp"], cols.get("f"),
                                  cols.get("ring_out")))
        off = None
        if self._fold is not None:
            # the epoch fold (_set_fold), refolded on the sets' median
            # period where one set's would grow past _REFOLD periods
            per_b = self._fold[1]
            if (self._k_max * np.max(np.abs(cols["per"] - per_b))
                    > self._REFOLD * per_b):
                self._set_fold(float(cols["t0"][0]), float(np.median(cols["per"])))
            off = cols["per"] - self._fold[1]
            off = off if np.any(off != 0.0) else None
        with ctx, large_occultors(self._large):
            tt = (self._t_mx if view is None else view[0])[None, :]
            # folded: the oblate and ringed models take the shifted times
            # tt_s, the spherical ones the shift inside their trace (_shifted)
            pof, tt_s = None, tt
            if off is not None:
                pof = col(off)
                tt_s = tt - self._k_mx[None, :] * pof
            # t0 - t_ref folded by whole periods, as in _prep
            d0 = cols["t0"] - self._t_ref
            if self._t_ref != 0.0:
                with np.errstate(all="ignore"):
                    nf = np.rint(d0 / cols["per"])
                d0 = d0 - np.where(np.isfinite(nf), nf, 0.0) * cols["per"]
            t0, per = col(d0), col(cols["per"])
            rp, a = col(cols["rp"]), col(cols["a"])
            ecc = cols["ecc"]
            inc = np.radians(cols["inc"])
            ci = col(np.cos(inc))
            w = np.radians(cols["w"])
            sq = np.sqrt(ecc)
            k, h = col(sq * np.cos(w)), col(sq * np.sin(w))
            fp = col(cols["fp"])
            if self._n_vec:
                uvec = mx.array(u_np, dtype=dt)
                u1 = u2 = None
            else:
                uvec = None
                u1, u2 = _ld_coeffs_batch(self.limb_dark, u_np)
                u1, u2 = col(u1), col(u2)

            if self._spotted:
                b_np = contact_geometry(
                    cols["a"], ecc, ecc * np.sin(w), np.cos(inc),
                    sqrt=np.sqrt, maximum=np.maximum)[1]
                sp = self._spot_array(cols["spots"], None)
                args = (self._t_mx[None, :], t0, col(cols["spot_epoch"] - self._t_ref),
                        per, a, col(b_np), rp, col(cols["prot"]),
                        col(np.radians(cols["istar"])), col(np.radians(cols["lam"])),
                        sp, uvec)
                if bool(np.any(ecc > 0.0)):
                    out = self._spot_fn("kh")(*args, k, h)
                else:
                    out = self._spot_fn("circ")(*args)
            elif self._ringed:
                from .rings import _check_ring
                _check_ring(cols["f"], cols["ring_in"], cols["ring_out"],
                            cols["ring_f"], cols["ring_tau"])
                b_np = contact_geometry(
                    cols["a"], ecc, ecc * np.sin(w), np.cos(inc),
                    sqrt=np.sqrt, maximum=np.maximum)[1]
                args = (tt_s, t0, per, a, col(b_np), rp,
                        col(cols["f"]), col(np.radians(cols["theta"])),
                        col(cols["ring_in"]), col(cols["ring_out"]),
                        col(cols["ring_f"]), col(cols["ring_tau"]), uvec)
                if bool(np.any(ecc > 0.0)):
                    out = self._ring_fn("kh")(*args, k, h)
                else:
                    out = self._ring_fn("circ")(*args)
            elif self._oblate:
                from .oblate import _check_domain
                from .oblate_tau import _check_tidal_domain
                if self._tidal:
                    # one eccentric set takes every set down that path
                    _check_tidal_domain(
                        cols["rp"], cols["tidal_q"], cols["a"], np.cos(inc),
                        ecc if bool(np.any(ecc > 0.0)) else None,
                        cols["mass_ratio"], large=self._large is True)
                else:
                    _check_domain(0.0 if self._large else cols["rp"], cols["f"])
                b_np = contact_geometry(
                    cols["a"], ecc, ecc * np.sin(w), np.cos(inc),
                    sqrt=np.sqrt, maximum=np.maximum)[1]
                secondary = self.transittype == "secondary"
                model = (self._oblate_eclipse_fn if secondary
                         else self._oblate_fn)
                args = (tt_s, t0, per, a, col(b_np), rp,
                        col(cols["tidal_q" if self._tidal else "f"]),
                        col(np.radians(cols["theta"])),
                        fp if secondary else uvec)
                mu = (col(cols["mass_ratio"]),) if self._tidal else ()
                if bool(np.any(ecc > 0.0)):
                    out = model("kh")(*args, k, h, *mu)
                else:
                    out = model("circ")(*args, *mu)
            elif self._tau_kernels():
                # light_curve's tau-kernel route, one row per set: an
                # eccentric set takes every set down the (k, h) orbit
                b_np = contact_geometry(
                    cols["a"], ecc, ecc * np.sin(w), np.cos(inc),
                    sqrt=np.sqrt, maximum=np.maximum)[1]
                last = ((fp,) if self.transittype == "secondary"
                        else (uvec,) if self._n_vec else (u1, u2))
                args = (tt, t0, per, a, col(b_np), rp, *last)
                if bool(np.any(ecc > 0.0)):
                    out = self._shifted(self._sph_tau_fn("kh"), pof)(*args, k, h)
                else:
                    out = self._shifted(self._sph_tau_fn("circ"), pof)(*args)
            elif self.integration == "contact":
                b_np = contact_geometry(
                    cols["a"], ecc, ecc * np.sin(w), np.cos(inc),
                    sqrt=np.sqrt, maximum=np.maximum)[1]
                ld = (uvec,) if self._n_vec else (u1, u2)
                out = self._shifted(self._batch_graph_fn(True), pof)(
                    tt, t0, per, rp, a, k, h, ci, fp, col(b_np), *ld)
            elif (not self._n_vec and self.transittype == "primary"
                  and self._kernel_usable()):
                # the fused model kernel, as light_curve uses it (see
                # _get_compiled): orbit and photometry in one pass, one row
                # per set. A circular set's cos i is light_curve's b / a,
                # with b = a cos i folded on the host, so each row is
                # light_curve's bit for bit.
                b_circ = col(cols["a"] * np.cos(inc))
                ci_k = mx.where(col(ecc == 0.0) > 0, b_circ / a, ci)
                # folded, the kernel takes per - per_b (_batch_kernel_fn)
                p_k = per
                if self._fold is not None:
                    p_k = pof if pof is not None else mx.zeros_like(per)
                out = self._batch_kernel_fn()(t0, p_k, rp, a, k, h, ci_k,
                                              u1, u2)
            else:
                ld = (uvec,) if self._n_vec else (u1, u2)
                out = self._shifted(self._batch_graph_fn(False), pof)(
                    tt, t0, per, rp, a, k, h, ci, fp, *ld)
            if view is not None:
                out = out[:, view[1]]
            res = np.array(out, dtype=np.float64)
        if (self.supersample_factor > 1
                and self.integration == "supersample"):
            res = res.reshape(n, self.t.size,
                              self.supersample_factor).mean(axis=2)
        return res

    def _batch_graph_fn(self, contact: bool):
        """light_curves' spherical graph, compiled as light_curve's graphs
        are; (1, m) times and (n, 1) columns in, (n, m) out. ``contact``: the contact
        rule, which takes b at conjunction after fp. The law's coefficients
        come last: (u1, u2), or the (n, n_w) vector of a vector law."""
        key = ("batch_graph", contact)
        fn = self._compiled.get(key)
        if fn is not None:
            return fn
        vec = bool(self._n_vec)
        dt = self.dtype

        def body(tt, t0, per, rp, a, k, h, ci, fp, ld, b=None):
            u1, u2, uvec = (None, None, ld[0]) if vec else (*ld, None)
            if not contact:
                phi = (2.0 * math.pi) * (tt - t0) / per
                z, front = separation_anchored(phi, k, h, a, ci)
                return self._photom(z, front, rp, u1, u2, fp, uvec=uvec)
            # exact contacts (linearised ones returned as is at e = 0);
            # in contact mode self._t_mx is the exposure mid-times
            if self.transittype == "secondary":
                centre, cs = _eclipse_split(t0, per, rp, a, ci, k, h)
            else:
                centre, cs = t0, contact_offsets_anchored(rp, a, b, k, h, ci)
            T, W = exposure_nodes(tt, centre, per, self.exp_time, cs, self.n_gl,
                                  dtype=dt)
            phi = (2.0 * math.pi) * (T - t0[..., None]) / per[..., None]
            z, front = separation_anchored(phi, k[..., None], h[..., None],
                                           a[..., None], ci[..., None])
            # every per-set column needs the trailing node axis
            nd = lambda c: None if c is None else c[..., None]  # noqa: E731
            f = self._photom(z, front, rp[..., None], nd(u1), nd(u2), nd(fp),
                             uvec=None if uvec is None else uvec[:, None, :])
            return mx.sum(f * W, axis=-1)

        if contact:
            def raw(tt, t0, per, rp, a, k, h, ci, fp, b, *ld):
                return body(tt, t0, per, rp, a, k, h, ci, fp, ld, b)
        else:
            def raw(tt, t0, per, rp, a, k, h, ci, fp, *ld):
                return body(tt, t0, per, rp, a, k, h, ci, fp, ld)
        fn = self._compiled[key] = mx.compile(raw)
        return fn

    def _batch_kernel_fn(self):
        """light_curves' fused-kernel graph, compiled as light_curve's is
        (the same ops fused the same way, so each row is light_curve's
        bit for bit); (n, 1) columns in, (n, len(t)) out."""
        fn = self._compiled.get("batch_kernel")
        if fn is None:
            from .anchored import pack_orbit_constants
            from .metal import make_model_core_metal
            # folded (_set_fold): the times are (d, k) on the fold's
            # period, and ``per`` is per - per_b
            if self._fold is None:
                core = make_model_core_metal(0.0)
                tt = self._t_mx
                xdat = mx.stack([tt, mx.zeros_like(tt)])
            else:
                core = make_model_core_metal(self._fold[1])
                xdat = self._xdat

            def raw(t0, per, rp, a, k, h, ci, u1, u2):
                n = t0.shape[0]
                flat = lambda c: mx.reshape(c, (n,))       # noqa: E731
                orb = pack_orbit_constants(flat(k), flat(h), flat(ci))
                return 1.0 + core(xdat, flat(t0), flat(per), flat(rp),
                                  flat(a), orb, flat(u1), flat(u2))
            fn = self._compiled["batch_kernel"] = mx.compile(raw)
        return fn

    def light_curve_mx(self, params) -> mx.array:
        """Model flux as an MLX array that stays in the graph, for building
        on in MLX -- differentiable in the parameters.

        Any ``TransitParams`` field may be an ``mx.array`` scalar (t0, per,
        rp, a, inc, ecc, w, fp, ``u`` or its entries, and the shape, ring
        and spot fields), and gradients flow to every such field. Python numbers stay constants, folded on
        the host exactly as ``light_curve`` folds them. With ``ecc`` a
        Python number the result is ``light_curve``'s bit for bit when the
        arrays are among t0, per, rp, fp, u and -- on an eccentric orbit
        -- a, which enter the graph as they are. An array ``inc`` or
        ``w``, or ``a`` on a circular orbit, is combined in-graph in the
        model dtype (b = a cos i, (k, h) = sqrt(e) (cos w, sin w)), which
        on an fp32 model is within ~1 ulp of the host fold. Every field
        must be a scalar and ``u`` a flat
        vector -- list, tuple, numpy or mx.array, or a list holding
        mx.array scalars; a wrong shape raises before anything is built.

        Returns the flux at the times given at construction, exposure-
        averaged for ``integration="contact"``. With ``supersample_factor``
        it is the raw supersampled grid -- reshape to (n_times, factor) and
        average, as ``light_curve`` does.

        Differentiable details:

        * an array-valued ``ecc`` enters as (e, w) directly, so d/d(ecc) is finite and correct at
          e = 0 -- the one-sided derivative, since e >= 0 -- and d/dw is
          exactly 0 there. Out of [0, 1) it raises ValueError whenever the
          value can be read (eagerly, or under ``mx.grad``); when it is
          traced -- under ``mx.vmap`` or a caller's ``mx.compile`` -- it
          cannot raise, and instead the output and every gradient are NaN.
        * a Python ``ecc`` keeps ``light_curve``'s own graph -- circular at
          e = 0, (k, h) above it -- so a fit that differentiates, say, only
          rp and t0 runs exactly as fast as ``light_curve``, fused kernel
          included. Only an array-valued ``ecc`` takes the (e, w) graph.
          For the quadratic law that forgoes the fused *model* kernel:
          measured 3-4x slower on an fp32 GPU model at
          2e6 points (3.0 vs 0.75-0.91 ms). The hybrid laws' photometry
          runs in their z-input kernel on every graph, this one included.
        * ``u`` may be a list, a numpy array, or an mx.array vector.
        * the contact-rule nodes move with the parameters, so a gradient
          is that of the quadrature actually evaluated.
        * pass t0 as fp64 (a Python float or an fp64 array): an absolute
          BJD stored in fp32 has already lost its precision (0.25 d at
          2.45e6), before the model subtracts its reference time in fp64.
        * under ``mx.grad`` MLX needs the CPU stream for *any* float64
          input. With an fp32 (GPU) model, differentiate float32 fields on
          the GPU; for an fp64 field such as an absolute t0, take the
          gradient inside ``with mx.stream(mx.cpu):`` (or use an fp64
          model, which lives there anyway).

        Precision: the graph is built on the model's own stream -- for
        ``dtype=mx.float64`` that is the CPU, as MLX has no float64 on Metal.
        The result is then a lazy fp64 array, so whatever you build on it
        must stay on the CPU too: wrap your own ops (and ``mx.grad``) in
        ``with mx.stream(mx.cpu):``. A float32 model (the default on Apple
        Silicon) lives on the GPU, as its inputs may.
        """
        uv = self._check_law(params)
        ctx = (mx.stream(self._stream) if self._stream is not None
               else _nullcontext())
        with ctx:
            return self._model_eval(params, uv)

