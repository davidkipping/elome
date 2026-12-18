"""anvil integration: the batched transit model and
a synthetic transit-fitting target.

``make_quad_transit_flux`` returns the engine-contract model function
    model_fn(v: (n_chains, 8), x: (2, m)) -> (n_chains, m) flux deviation
and is pure elome (mlx + numpy only); ``make_hybrid_transit_flux`` is its
counterpart for the hybrid limb-darkening laws, optionally on a spotted
star, and ``make_moon_transit_flux`` a planet with a moon. ``make_target``
assembles the
full sampling problem (chunked likelihood + transform + synthetic data);
the engine is imported lazily, so the core package stays standalone.

Model-space parameters v (all O(1), float32-safe offsets):
    0: t0_off  mid-transit offset from t0_ref [days]
    1: p_off   period offset from period_ref [days]
    2: r       radius ratio Rp/R*
    3: b       impact parameter
    4: a       scaled semi-major axis a/R*
    5: q1      Kipping (2013) triangular LD
    6: q2      Kipping (2013) triangular LD
    7: df0     baseline flux deviation from 1

``x`` rows: dt (per-orbit residual times, float64-preprocessed) and k
(orbit numbers). Predicts the flux *deviation* df0 + (F - 1), matching
data y - 1.
"""

from __future__ import annotations

import math

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .eclipse import light_travel_delay, occultation_offset_dev
from .eclipse import occultation_offset as _occultation_offset
from .exposure import gauss_legendre
from .flux import flux_dev
from .ld import q_to_u, q_to_u_np, u_to_q_np
from .orbit import (epoch_center_times, occultation_center_times,
                    separation_circular, tau_from_epochs)
from .trig import sincos

__all__ = ["make_quad_transit_flux", "make_target", "QuadTransitTarget",
           "import_engine", "make_ecc_transit_flux", "make_ecc_target",
           "EccTransitTarget", "ecc_constraint_penalty",
           "PenalizedLogLike", "PARAM_NAMES", "PARAM_NAMES_ECC",
           "make_transit_target", "TransitTarget", "DEFAULT_BOUNDS",
           "make_hybrid_transit_flux", "transit_param_names",
           "make_eclipse_flux", "make_moon_transit_flux",
           "VernierMoonPeriod", "vernier_moon_period", "FathomLogLike"]

PARAM_NAMES = ["t0_off", "p_off", "r", "b", "a", "q1", "q2", "df0"]


def import_engine():
    """Import the anvil sampling engine.

    Returns (engine_module, ChunkedGaussianLogLike). A missing engine
    raises ImportError with the install command; an ``anvil`` that is
    present but fails to import (a missing dependency of its own, or an
    unrelated package of the same name) re-raises that error.
    """
    import importlib.util
    if importlib.util.find_spec("anvil") is None:
        raise ImportError(
            "the anvil MCMC engine is not installed; install it with "
            "`pip install git+https://github.com/davidkipping/anvil`")
    try:
        import anvil as engine
        from anvil.precision import ChunkedGaussianLogLike
    except ImportError as err:
        raise ImportError(
            "an 'anvil' package is installed but is not the anvil MCMC "
            f"engine, or failed to import: {err}") from err
    return engine, ChunkedGaussianLogLike


def make_quad_transit_flux(period_ref: float, analytic_vjp: bool = True,
                           core: str = "metal"):
    """Engine-contract batched model. period_ref is baked in as a plain
    Python float (a numpy scalar here would silently force-evaluate the
    graph mid-compile).

    core selects the photometric implementation (identical forward math):
      "metal"    — fused Metal kernels on the fp32 GPU stream, silently
                   falling back to "analytic" for fp64/CPU/unsupported
                   machines (the default; anvil's fp64 verification path
                   and CPU data generation ride the fallback);
      "analytic" — MLX graph forward + ALFM19 closed-form backward
                   ("graph" is an alias, as for make_ecc_transit_flux);
      "autodiff" — pure reverse-mode autodiff (the reference).
    analytic_vjp=False is a back-compat alias for core="autodiff"."""
    period_ref = float(period_ref)
    if not analytic_vjp:
        core = "autodiff"
    if core == "metal":
        from .anchored import pack_orbit_constants
        from .metal import (_gpu_stream_active, flux_dev_metal,
                            make_model_core_metal, metal_available)
        graph_fn = _build_graph_model(period_ref, flux_dev_metal)
        if not metal_available():
            return graph_fn
        model_core = make_model_core_metal(period_ref)

        def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
            # Fused path: whole orbit + photometry in one kernel. The
            # circular MODE is kept (8 parameters, b sampled directly) but
            # runs on the same kernel as the eccentric model, with
            # k = h = 0 and cos i = b / a — exact, since the anchored orbit
            # degenerates to the circular one, and the kernel skips the
            # Kepler solve on e == 0 chains. Anything the kernel can't
            # serve (fp64, CPU stream — anvil's data generation and
            # verification paths) falls back to the graph model.
            if (v.dtype == mx.float32 and x.dtype == mx.float32
                    and _gpu_stream_active()):
                u1, u2 = q_to_u(v[:, 5], v[:, 6])
                zero = mx.zeros_like(v[:, 3])
                orb = pack_orbit_constants(zero, zero, v[:, 3] / v[:, 4])
                dev = model_core(x, v[:, 0], v[:, 1], v[:, 2], v[:, 4],
                                 orb, u1, u2)
                return v[:, 7:8] + dev
            return graph_fn(v, x)

        return flux_dev_fn
    elif core in ("analytic", "graph"):
        from .vjp import flux_dev_analytic as core_fn
    elif core == "autodiff":
        core_fn = flux_dev
    else:
        raise ValueError(f"unknown core {core!r}")
    return _build_graph_model(period_ref, core_fn)


def _build_graph_model(period_ref: float, core):
    def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
        dt, k = x[0], x[1]
        t0_off, p_off = v[:, 0:1], v[:, 1:2]
        r, b, a = v[:, 2:3], v[:, 3:4], v[:, 4:5]
        q1, q2 = v[:, 5:6], v[:, 6:7]
        df0 = v[:, 7:8]
        u1, u2 = q_to_u(q1, q2)
        period = period_ref + p_off
        tau = tau_from_epochs(dt[None, :], k[None, :], t0_off, p_off, period)
        z = separation_circular(tau, period, b, a)
        return df0 + core(z, r, u1, u2)

    return flux_dev_fn


# ---------------------------------------------------------------------------
# hybrid limb darkening, optionally on a spotted star
# ---------------------------------------------------------------------------

_HYBRID_LAWS = ("hybrid2", "hybrid4", "hybrid5")
_SPOT_FIELDS = ("lon", "sinlat", "rad", "contrast")
_MOON_NAMES = ("moon_r", "moon_a", "moon_p_off", "moon_q", "cos_moon_inc",
               "moon_node", "moon_phase")
_MOON_PERIOD_COORDS = ("offset", "vernier")
_COORDS = ("native", "fathom")
_FATHOM = ("log_depth", "zeta", "log_t14")
_DEG = math.pi / 180.0


def transit_param_names(limb_dark: str = "quadratic", eccentric: bool = False,
                        n_spots: int = 0, transittype: str = "primary",
                        timing: str = "transit", moon: bool = False,
                        moon_eccentric: bool = False,
                        moon_period_coords: str = "offset",
                        coords: str = "native") -> list:
    """The model-space parameter vector's names, in order, for
    ``make_transit_target``'s options:

        t0_off, p_off, r, b, a, the limb darkening's q1..qn,
        [secosw, sesinw], [per spot j = 1..K: lonj, sinlatj, radj,
        contrastj, then prot, cos_istar, lam], [moon_r, moon_a, moon_p_off,
        moon_q, cos_moon_inc, moon_node, moon_phase, [moon_secosw,
        moon_sesinw]], [fp], df0

    With a secondary eclipse (``transittype`` "secondary" or "both";
    ``make_eclipse_flux``) the planet's flux ratio ``fp`` comes before
    ``df0``; an eclipse alone has no limb darkening, so no q. With
    ``timing="occultation"`` the first entry is ``tocc_off``, the
    mid-occultation time's offset, in place of ``t0_off``.

    The quadratic law's are ``PARAM_NAMES`` / ``PARAM_NAMES_ECC``. A
    hybrid law's q are those of its prior (``ld.hybrid2_from_q``,
    ``ld.hybrid4_from_q``, ``ld.simplex_from_q``): n = 2, 4, 5. A spot's
    longitude (at ``spot_epoch``) and angular radius are in degrees, its
    latitude as its sine (uniform over the sphere), its contrast the
    spot's intensity over the photosphere's; the star's rotation period
    ``prot`` in days, its spin axis's inclination as cos(istar) (isotropic)
    and the sky-projected obliquity ``lam`` in degrees.

    With ``moon`` (``make_moon_transit_flux``; a primary transit of an
    unspotted star): the moon's radius and semi-major axis in planet radii,
    its period's offset from ``moon_period_ref`` [days], its mass over the
    planet's, cos of its orbit's sky inclination (isotropic with the node
    uniform), the node and its phase at t0 in degrees (``TransitParams``'
    moon fields), and with ``moon_eccentric`` its (sqrt(e) cos w, sqrt(e)
    sin w). With ``moon_period_coords="vernier"`` the period's offset
    ``moon_p_off`` is replaced, in its place, by ``moon_advance`` and
    ``moon_orbits`` (``VernierMoonPeriod``).

    With ``coords="fathom"`` (a circular primary transit of an unspotted
    star, without a moon) r, b and a are replaced, in their places, by the
    fathom coordinates ``log_depth``, ``zeta`` and ``log_t14``
    (``elome.fathom``)."""
    if coords not in _COORDS:
        raise ValueError(f"coords must be one of {_COORDS}; got {coords!r}")
    if coords == "fathom" and (eccentric or int(n_spots) or moon
                               or transittype != "primary"):
        raise ValueError("coords='fathom' is for a circular primary transit "
                         "of an unspotted star without a moon: "
                         "eccentric=False, n_spots=0, moon=False, "
                         "transittype='primary'")
    if transittype not in ("primary", "secondary", "both"):
        raise ValueError("transittype must be 'primary', 'secondary' or "
                         f"'both'; got {transittype!r}")
    if timing not in ("transit", "occultation"):
        raise ValueError("timing must be 'transit' or 'occultation'; got "
                         f"{timing!r}")
    eclipse = transittype != "primary"
    if timing == "occultation" and not eclipse:
        raise ValueError("timing='occultation' times a secondary eclipse: "
                         "pass transittype='secondary' or 'both'")
    if eclipse and int(n_spots):
        raise ValueError("a secondary eclipse is for an unspotted star: "
                         "n_spots=0")
    if moon_eccentric and not moon:
        raise ValueError("moon_eccentric=True describes a moon: pass moon=True")
    if moon_period_coords not in _MOON_PERIOD_COORDS:
        raise ValueError(f"moon_period_coords must be one of "
                         f"{_MOON_PERIOD_COORDS}; got {moon_period_coords!r}")
    if moon_period_coords != "offset" and not moon:
        raise ValueError("moon_period_coords= describes a moon: pass moon=True")
    if moon and (eclipse or int(n_spots)):
        raise ValueError("a moon is for a primary transit of an unspotted "
                         "star: transittype='primary', n_spots=0")
    if transittype == "secondary" and limb_dark != "quadratic":
        raise ValueError("an eclipse alone has no limb darkening: limb_dark= "
                         "applies with transittype='both'")
    if limb_dark == "quadratic":
        n_q = 2
    elif limb_dark in _HYBRID_LAWS:
        from .hybrid import get_law
        n_q = get_law(limb_dark).n_w
    else:
        raise ValueError(f"unknown limb_dark {limb_dark!r}; expected "
                         f"'quadratic' or one of {_HYBRID_LAWS}")
    n_spots = int(n_spots)
    if n_spots < 0:
        raise ValueError("n_spots must be >= 0")
    if n_spots and limb_dark == "quadratic":
        raise ValueError("a spotted star needs a hybrid law (limb_dark="
                         "'hybrid2' | 'hybrid4' | 'hybrid5')")
    names = ["tocc_off" if timing == "occultation" else "t0_off", "p_off"]
    names += (["log_depth", "zeta", "log_t14"] if coords == "fathom"
              else ["r", "b", "a"])
    if transittype != "secondary":
        names += [f"q{j}" for j in range(1, n_q + 1)]
    if eccentric:
        names += ["secosw", "sesinw"]
    for j in range(1, n_spots + 1):
        names += [f"{f}{j}" for f in _SPOT_FIELDS]
    if n_spots:
        names += ["prot", "cos_istar", "lam"]
    if moon:
        moon_names = list(_MOON_NAMES)
        if moon_period_coords == "vernier":
            i = moon_names.index("moon_p_off")
            moon_names[i:i + 1] = ["moon_advance", "moon_orbits"]
        names += moon_names
        if moon_eccentric:
            names += ["moon_secosw", "moon_sesinw"]
    if eclipse:
        names += ["fp"]
    return names + ["df0"]


def _w_from_q(limb_dark: str, q: mx.array) -> mx.array:
    """(n, n_w) q in the unit cube -> the law's shape weights, uniform on
    its physical region (``elome.ld``)."""
    from .ld import hybrid2_from_q, hybrid4_from_q, simplex_from_q
    if limb_dark == "hybrid2":
        return mx.stack(hybrid2_from_q(q[:, 0], q[:, 1]), axis=-1)
    if limb_dark == "hybrid4":
        return hybrid4_from_q(q)
    return simplex_from_q(q)


# the star-alone term's exposure average (make_hybrid_transit_flux): the
# three-point Gauss-Legendre nodes on [-1, 1] and weights summing to 1
_STAR_GL_X, _STAR_GL_W = (tuple(float(v) for v in a) for a in gauss_legendre(3))
_STAR_GL_W = tuple(w / 2.0 for w in _STAR_GL_W)


def make_hybrid_transit_flux(period_ref: float, limb_dark: str = "hybrid4",
                             eccentric: bool = False, n_spots: int = 0,
                             exp_time: float = 0.0,
                             integration: str = "contact", n_gl: int = 5,
                             n_sub: int = 1, relative: bool = True,
                             large_occultor: bool = False):
    """Engine-contract batched model for a hybrid limb-darkening law:
    v = (n_chains, d) with ``transit_param_names(limb_dark, eccentric,
    n_spots)`` and x = (2, m) epoch-centered times -- (3, m) with spots,
    the third row each point's time since ``spot_epoch`` -- returning
    df0 + (F - 1), (n_chains, m).

    The photometry is ``metal.flux_dev_from_tau``: float32 on the GPU
    runs the hybrid (and, with spots, the spot) Metal kernels, float64 the
    graph on the CPU stream, so anvil's two precisions share this one
    function. ``exp_time`` (days) > 0 integrates each exposure by
    ``integration`` ("contact", "supersample" or "none"; ``n_gl``,
    ``n_sub`` as there). A spotted model is evaluated eagerly: it raises
    under ``mx.compile`` (run anvil with ``compile_step=False``).

    ``relative`` (spots only): the flux relative to the spotted star's own
    level at each time, (1 + dF) / (1 + dF_star) - 1, with dF_star the
    same model with the planet half an orbit away -- what a light curve
    normalised to its out-of-transit level measures. With exposures the
    star term is averaged by three-point Gauss-Legendre, not by
    ``integration``: with the planet hidden there is nothing to split, and
    the event search and most nodes are saved (the relative model's error
    stays below 0.1 ppm, even for a star turning in a day at long
    cadence, a spot rotating onto the disc mid-exposure).
    False: relative to the unspotted star (``flux_dev_from_tau``'s
    normalisation), which leaves ``df0`` to absorb the spots' visible
    deficit, a ridge HMC samples poorly.

    ``large_occultor``: whether r may exceed 1 (``make_transit_target``
    sets it from its box on r), passed to ``flux_dev_from_tau``: only
    then do the kernels and the float64 graph carry the large-occultor
    form of the columns, which costs them a little at r < 1 and without
    which their error grows as r^5 beyond r = 1.
    """
    from .metal import flux_dev_from_tau
    period_ref = float(period_ref)
    if limb_dark not in _HYBRID_LAWS:
        raise ValueError(f"limb_dark must be one of {_HYBRID_LAWS}; the "
                         "quadratic law is make_quad_transit_flux")
    names = transit_param_names(limb_dark, eccentric, n_spots)
    col = {n: i for i, n in enumerate(names)}
    iq, n_q = col["q1"], sum(n[0] == "q" and n[1:].isdigit() for n in names)
    K = int(n_spots)
    exp_time = float(exp_time)

    def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
        t0_off, p_off = v[:, 0:1], v[:, 1:2]
        period = period_ref + v[:, 1]
        tau = tau_from_epochs(x[0][None, :], x[1][None, :], t0_off, p_off,
                              period[:, None])
        kw = {}
        if eccentric:
            k, h, _, _ = _ecc_orbit_from_v(v, ik=col["secosw"])
            kw.update(secosw=k, sesinw=h)
        if K:
            sp = mx.reshape(v[:, col["lon1"]:col["lon1"] + 4 * K], (-1, K, 4))
            # the sines kept off +-1, where arcsin's and arccos's slopes are
            # infinite (a float32 sigmoid reaches its box's edge exactly)
            lat = mx.arcsin(mx.clip(sp[..., 1], -1.0 + 1e-6, 1.0 - 1e-6))
            kw.update(
                spots=mx.stack([sp[..., 0] * _DEG, lat, sp[..., 2] * _DEG,
                                sp[..., 3]], axis=-1),
                spot_time=mx.broadcast_to(x[2][None, :], tau.shape),
                prot=v[:, col["prot"]],
                istar=mx.arccos(mx.clip(v[:, col["cos_istar"]], -1.0 + 1e-6,
                                        1.0 - 1e-6)),
                lam=v[:, col["lam"]] * _DEG)
        def dev(tt, exp=exp_time, **over):
            return flux_dev_from_tau(
                tt, period, v[:, 4], v[:, 3], v[:, 2], limb_dark=limb_dark,
                u=_w_from_q(limb_dark, v[:, iq:iq + n_q]), exp_time=exp,
                integration=integration if exp > 0.0 else "none",
                n_gl=n_gl, n_sub=n_sub, large_occultor=large_occultor,
                **{**kw, **over})
        if K and relative:
            # the star alone: the same times on the star's clock, the planet
            # at the opposite conjunction (behind the star, which hides it),
            # the data's window around transit moved to one around occultation
            shift = (0.5 if not eccentric else _occultation_offset(k, h)[:, None])
            s = tau + shift * period[:, None]
            behind = s - period[:, None] * mx.round(s / period[:, None])
            if exp_time > 0.0 and integration == "contact":
                # nothing to split (the planet makes no events, a spot
                # turning onto the disc is split by no rule): each exposure
                # by three-point Gauss-Legendre, with no event search; the
                # supersample rule, searching nothing, serves both terms
                m, st = tau.shape[1], kw["spot_time"]
                d = [0.5 * exp_time * x for x in _STAR_GL_X]
                nodes = dev(mx.concatenate([behind + x for x in d], axis=1), 0.0,
                            spot_time=mx.concatenate([st + x for x in d], axis=1))
                star = sum(w * nodes[:, i * m:(i + 1) * m]
                           for i, w in enumerate(_STAR_GL_W))
            else:
                star = dev(behind)
            return v[:, -1:] + (dev(tau) - star) / (1.0 + star)
        return v[:, -1:] + dev(tau)

    return flux_dev_fn


# ---------------------------------------------------------------------------
# a planet with a moon
# ---------------------------------------------------------------------------

class VernierMoonPeriod:
    """The moon's period in vernier coordinates (Hippke & Heller 2026,
    arXiv:2612.24953): for gradient-free samplers only.

    The light curve fixes the moon's phase only near each transit, so its
    period aliases: periods that bring the moon back to nearly the same
    phases at the observed transits fit nearly as well, a comb of narrow
    modes about P_m^2 / P apart. Writing the number of moon orbits per
    planet orbit as

        nu = P / P_m = n + r + c,

    with n = floor(``moon_orbits``) a whole number and r = ``moon_advance``
    in [0, 1) the moon's phase advance per planet orbit (in turns), the
    moon's phase at transit E is ``moon_phase`` + E r (mod 1) whatever n:
    the aliases become neighbouring plateaus in n, which a sampler crosses
    freely. ``moon_phase`` is already the phase at the reference transit.

    The constant c = frac(P_ref / P_m,ref) - 1/2 puts the guessed period at
    r = 1/2, so the seam of r (0 and 1 meet) lies opposite the guess. A
    period whose phase advance is near 0 is then not cut in two.

    The prior stays uniform in P_m: ``log_weight`` = log |dP_m / dr| =
    log P - 2 log nu is added to the likelihood, and the period's box is
    P / (n_hi + 1 + c) to P / (n_lo + c). The floor makes the likelihood
    piecewise constant in ``moon_orbits``: its gradient is zero and its
    plateaus step, so a gradient-based sampler (HMC, ChEES) cannot use
    these coordinates. ``make_transit_target`` marks the target
    ``supports_grad=False``.
    """

    def __init__(self, period_ref: float, moon_period_ref: float, n_lo: int,
                 n_hi: int):
        self.per_ref, self.mper_ref = float(period_ref), float(moon_period_ref)
        self.nu_ref = self.per_ref / self.mper_ref
        self.c = (self.nu_ref - math.floor(self.nu_ref)) - 0.5
        self.n_ref = math.floor(self.nu_ref)        # floor(nu_ref - c)
        self.n_lo, self.n_hi = int(n_lo), int(n_hi)

    def _dnu(self, adv, orb, xp):
        n = xp.clip(xp.floor(orb), self.n_lo, self.n_hi)
        return (n - self.n_ref) + (adv - 0.5)        # nu - nu_ref, no cancellation

    def moon_p_off(self, p_off, adv, orb):
        """P / nu - P_m,ref, in the graph."""
        dnu = self._dnu(adv, orb, mx)
        return (p_off - self.mper_ref * dnu) / (self.nu_ref + dnu)

    def log_weight(self, p_off, adv, orb):
        """log |dP_m / d moon_advance|: keeps the prior uniform in P_m."""
        dnu = self._dnu(adv, orb, mx)
        return mx.log(self.per_ref + p_off) - 2.0 * mx.log(self.nu_ref + dnu)

    def to_vernier(self, period, moon_per):
        """(moon_advance, moon_orbits) of a planet and moon period (host,
        float64); moon_orbits at the middle of its plateau."""
        dnu = float(period) / float(moon_per) - self.nu_ref
        k = math.floor(dnu + 0.5)
        n = self.n_ref + k
        if not self.n_lo <= n <= self.n_hi:
            raise ValueError(f"moon_per={moon_per} has moon_orbits {n}, outside "
                             f"its box [{self.n_lo}, {self.n_hi}]")
        return dnu - k + 0.5, n + 0.5

    def moon_period(self, p_off, adv, orb):
        """The moon's period [days] (host, float64 numpy)."""
        p_off, adv, orb = (np.asarray(z, np.float64) for z in (p_off, adv, orb))
        dnu = self._dnu(adv, orb, np)
        return (self.per_ref + p_off) / (self.nu_ref + dnu)

    def period_box(self, period=None):
        """The moon period's (min, max) [days] at planet period ``period``
        (default the reference)."""
        P = self.per_ref if period is None else float(period)
        return P / (self.n_hi + 1 + self.c), P / (self.n_lo + self.c)


def vernier_moon_period(period_guess, moon_period_guess, moon_per_min,
                        moon_per_max) -> tuple:
    """The ``moon_orbits`` bounds (n_lo, n_hi) whose box covers moon
    periods from ``moon_per_min`` to ``moon_per_max`` (days), for
    ``make_transit_target(..., moon_period_coords="vernier",
    bounds={"moon_orbits": (n_lo, n_hi)})``. The box is whole plateaus,
    so it reaches a little beyond the range asked for (at most one alias
    spacing, about P_m^2 / P, at each end); ``TransitTarget.moon_period_box``
    gives it exactly."""
    lo, hi = float(moon_per_min), float(moon_per_max)
    if not 0.0 < lo < hi:
        raise ValueError("need 0 < moon_per_min < moon_per_max")
    v = VernierMoonPeriod(period_guess, moon_period_guess, 1, 1)
    n_lo = math.floor(float(period_guess) / hi - v.c)
    n_hi = math.floor(float(period_guess) / lo - v.c)
    if n_lo < 1:
        raise ValueError("moon_per_max must be shorter than the planet's "
                         "period (at least one moon orbit per planet orbit)")
    return n_lo, n_hi

def make_moon_transit_flux(period_ref: float, moon_period_ref: float,
                           limb_dark: str = "quadratic", eccentric: bool = False,
                           moon_eccentric: bool = False, exp_time: float = 0.0,
                           integration: str = "contact", n_gl: int = 5,
                           n_sub: int = 1, large_occultor: bool = False,
                           moon_period_coords: str = "offset",
                           moon_orbits=None):
    """Engine-contract batched model of a planet with a moon: v = (n_chains,
    d) with ``transit_param_names(limb_dark, eccentric, moon=True,
    moon_eccentric=moon_eccentric)`` and x = (3, m), the epoch-centered
    times and orbit numbers and each point's reference turns of the moon,
    ``moons.moon_turns_ref(k, period_ref, moon_period_ref)`` -- returning
    df0 + (F - 1), (n_chains, m).

    ``TransitModel``'s moon route (``moons_tau``), every chain in one pass:
    the quadratic law (q1, q2) with its lens closure, or a hybrid law
    through its q prior, exact. The barycentre follows (t0_off, p_off, b,
    a[, secosw, sesinw]) as the planet does in the other models; the moon's
    period is ``moon_period_ref`` + moon_p_off, its phase split from the
    references in x, so float32 holds it far from t0. ``exp_time`` (days)
    > 0 integrates each exposure by ``integration``: "contact" (split at
    the kinks of each exposure, ``n_gl`` nodes per piece), "supersample"
    (``n_sub`` uniform nodes) or "none". Evaluated eagerly: it raises under
    ``mx.compile`` (run anvil with ``compile_step=False``).

    ``large_occultor``: whether r may exceed 1, as
    ``make_hybrid_transit_flux``'s.

    ``moon_period_coords="vernier"`` samples the period as
    (moon_advance, moon_orbits) instead of moon_p_off, with
    ``moon_orbits=(n_lo, n_hi)`` its whole-number box: see
    ``VernierMoonPeriod``. For gradient-free samplers only.
    """
    period_ref, moon_period_ref = float(period_ref), float(moon_period_ref)
    if not (math.isfinite(period_ref) and math.isfinite(moon_period_ref)
            and period_ref > 0.0 and moon_period_ref > 0.0):
        raise ValueError("period_ref and moon_period_ref must be finite and > 0")
    if limb_dark != "quadratic" and limb_dark not in _HYBRID_LAWS:
        raise ValueError(f"limb_dark must be 'quadratic' or one of "
                         f"{_HYBRID_LAWS}; got {limb_dark!r}")
    if integration not in ("contact", "supersample", "none"):
        raise ValueError("integration must be 'contact', 'supersample' or "
                         f"'none'; got {integration!r}")
    names = transit_param_names(limb_dark, eccentric, moon=True,
                                moon_eccentric=moon_eccentric,
                                moon_period_coords=moon_period_coords)
    col = {n: i for i, n in enumerate(names)}
    vern = None
    if moon_period_coords == "vernier":
        if moon_orbits is None:
            raise ValueError("moon_period_coords='vernier' needs moon_orbits="
                             "(n_lo, n_hi)")
        vern = VernierMoonPeriod(period_ref, moon_period_ref, *moon_orbits)
    elif moon_orbits is not None:
        raise ValueError("moon_orbits= is for moon_period_coords='vernier'")
    iq, n_q = col["q1"], sum(n[0] == "q" and n[1:].isdigit() for n in names)
    exp_time = float(exp_time)
    contact = exp_time > 0.0 and integration == "contact"
    off = (np.linspace(-0.5 * exp_time, 0.5 * exp_time, int(n_sub))
           if exp_time > 0.0 and integration == "supersample" and n_sub > 1
           else np.zeros(1))
    # a cos kept off +-1, where arccos's slope is infinite
    lim = 1.0 - 1e-6
    if limb_dark != "quadratic":
        from .hybrid import get_law
        law = get_law(limb_dark)

    def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
        from .anchored import anchor_constants
        from .moons import moon_orbit_kh
        from .moons_tau import flux_dev_moon_t, sample_count
        dt = v.dtype
        n, m = v.shape[0], x.shape[1]
        c = lambda name: v[:, col[name]]
        r, b, a = v[:, 2], v[:, 3], v[:, 4]
        if eccentric:
            k, h, ci, e = _ecc_orbit_from_v(v, ik=col["secosw"])
            ecc = anchor_constants(k, h)
        else:
            ci, ecc, e = b / a, None, mx.zeros_like(a)
        orbit, e_m = None, mx.zeros_like(a)
        if moon_eccentric:
            km, hm, e_m = _shrink_kh(c("moon_secosw"), c("moon_sesinw"))
            orbit = moon_orbit_kh(km, hm)
        P = dict(t0_off=v[:, 0], p_off=v[:, 1], per=period_ref + v[:, 1], a=a,
                 inc=mx.arccos(mx.clip(ci, -lim, lim)), ecc=ecc, rp=r,
                 rs=r * c("moon_r"), a_ps=r * c("moon_a"), q=c("moon_q"),
                 m_off=(c("moon_p_off") if vern is None else vern.moon_p_off(
                     v[:, 1], c("moon_advance"), c("moon_orbits"))),
                 moon_inc=mx.arccos(mx.clip(c("cos_moon_inc"), -lim, lim)),
                 node=c("moon_node") * _DEG, phase=c("moon_phase") * _DEG,
                 orbit=orbit, per_ref=period_ref, mper_ref=moon_period_ref)
        # host bounds over the chains: the barycentre's fastest sky speed,
        # and the contact rule's event samples
        hv = {key: mx.stop_gradient(val) for key, val in dict(
            a=a, per=P["per"], e=e, rp=r, rs=P["rs"], a_ps=P["a_ps"], e_m=e_m,
            mper=moon_period_ref + P["m_off"]).items()}
        mx.eval(*hv.values())                                   # one sync for them all
        hv = {key: np.array(val, dtype=np.float64) for key, val in hv.items()}
        P["speed"] = float(np.max(2.0 * math.pi * hv["a"] / hv["per"]
                                  * np.sqrt((1.0 + hv["e"]) / (1.0 - hv["e"]))))
        P["moon_e"] = hv["e_m"]
        if limb_dark == "quadratic":
            kind = ("quad",) + tuple(q_to_u(v[:, iq], v[:, iq + 1]))
        else:
            kind = ("hybrid", law, _w_from_q(limb_dark, v[:, iq:iq + n_q]))
        n_sample = None
        if contact:
            n_sample = max(sample_count(exp_time, *(float(hv[key][i]) for key in (
                "a", "per", "rp", "a_ps", "mper", "rs", "e", "e_m"))) for i in range(n))
        rows = [x[0], x[1], x[2]]
        if off.size > 1:
            # supersampling: the nodes as further points (tau is unwrapped:
            # an offset leaves k and the moon's turns alone)
            rows = [mx.concatenate([rows[0] + float(o) for o in off]),
                    mx.concatenate([rows[1]] * off.size),
                    mx.concatenate([rows[2]] * off.size)]
        dev = flux_dev_moon_t(*rows, P, kind, large_occultor,
                              exp_time if contact else 0.0, n_gl, n_sample, n_sets=n)
        if off.size > 1:
            dev = mx.mean(dev.reshape(n, off.size, m), axis=1)
        return v[:, -1:] + dev

    return flux_dev_fn


# ---------------------------------------------------------------------------
# secondary eclipses
# ---------------------------------------------------------------------------

def _fixed_orbit(ecc, w):
    """(secosw, sesinw) of a fixed orbit, as Python floats; w in degrees."""
    if (ecc is None) != (w is None):
        raise ValueError("a fixed orbit needs both ecc= and w= (degrees)")
    ecc = float(ecc)
    if not 0.0 <= ecc < E_MAX_NUMERICAL:
        raise ValueError(f"ecc must be in [0, {E_MAX_NUMERICAL}); got {ecc}")
    s = math.sqrt(ecc)
    return s * math.cos(math.radians(w)), s * math.sin(math.radians(w))


def make_eclipse_flux(period_ref: float, transittype: str = "secondary",
                      limb_dark: str = "quadratic", eccentric: bool = False,
                      ecc=None, w=None, timing: str = "transit", rstar=None,
                      exp_time: float = 0.0, integration: str = "contact",
                      n_gl: int = 5, n_sub: int = 1,
                      large_occultor: bool = False):
    """Engine-contract batched model with a secondary eclipse: v =
    (n_chains, d) with ``transit_param_names(limb_dark, eccentric,
    transittype=, timing=)`` and x the float64-conditioned times: (2, m)
    about the transits, ``orbit.epoch_center_times``, or for
    ``timing="occultation"`` (3, m) about the nearer event,
    ``orbit.occultation_center_times`` (with ``dev_ref=
    eclipse.occultation_offset_dev(secosw, sesinw)`` of a fixed orbit, 0
    otherwise); returning df0 + (F - 1), (n_chains, m). Pure Elómë, as
    every model function here: any sampler can call it.

    The star and a planet of flux ratio fp (a uniform disc), relative to
    their combined light out of any event:

        F - 1 = (transit + eclipse - fp) / (1 + fp),

    transit and eclipse the deviations ``metal.flux_dev_from_tau`` gives
    (the eclipse's is fp times the planet's visible fraction), so data
    normalised to the out-of-eclipse level are fit as they are.
    ``transittype``: "secondary" (the eclipse alone; no limb darkening)
    or "both" (transit and eclipse, sharing the orbit).

    ``timing`` picks the time that is sampled: "transit" (``t0_off``,
    mid-transit; mid-occultation follows from P, e, w and the light travel
    time) or "occultation" (``tocc_off``, mid-occultation; mid-transit
    follows the other way). The two are one model in two coordinates.
    Mid-occultation is the superior conjunction, plus the delay.

    The orbit: circular (the default); sampled, ``eccentric=True``
    ((secosw, sesinw) in v, as the transit models); or fixed, ``ecc=``
    and ``w=`` (degrees, batman's convention). e and w set the eclipse's
    time and duration either way.

    ``rstar`` (solar radii): add the light-travel time across the orbit,
    ``eclipse.light_travel_delay`` (about 2 a / c), to the occultation
    time; None leaves it out (TransitModel's geometry). Times in days.

    Exposures: ``exp_time`` (days) > 0 integrates the transit and the
    eclipse alike by ``integration`` (``n_gl``, ``n_sub``): the contact
    rule splits the eclipse at its own contacts.

    ``large_occultor``: whether r may exceed 1, for a hybrid law's transit
    (``make_hybrid_transit_flux``).
    """
    from .metal import _INT_MODES, flux_dev_from_tau
    period_ref = float(period_ref)
    if integration not in _INT_MODES:
        raise ValueError(f"integration must be one of {sorted(_INT_MODES)}; "
                         f"got {integration!r}")
    if transittype not in ("secondary", "both"):
        raise ValueError("make_eclipse_flux models a secondary eclipse: "
                         "transittype='secondary' or 'both'")
    names = transit_param_names(limb_dark, eccentric, transittype=transittype,
                                timing=timing)
    col = {n: i for i, n in enumerate(names)}
    fixed = ecc is not None or w is not None
    if fixed and eccentric:
        raise ValueError("ecc=, w= fix the orbit and eccentric=True samples "
                         "it: pass one or the other")
    # the occultation's offset from half an orbit (``occultation_offset_dev``)
    # and the host's guess of it, ``dev_ref``: a fixed orbit's, else 0
    dev_ref = 0.0
    if fixed:
        kf, hf = _fixed_orbit(ecc, w)
        dev_ref = occultation_offset_dev(kf, hf)
    if rstar is not None and not float(rstar) > 0.0:
        raise ValueError("rstar (solar radii) must be > 0")
    exp_time = float(exp_time)
    both = transittype == "both"
    if both:
        iq = col["q1"]
        n_q = sum(n[0] == "q" and n[1:].isdigit() for n in names)
    exp_kw = dict(exp_time=exp_time, n_gl=n_gl, n_sub=n_sub,
                  integration=integration if exp_time > 0.0 else "none")

    def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
        period = period_ref + v[:, 1]
        per = period[:, None]
        tau = tau_from_epochs(x[0][None, :], x[1][None, :], v[:, 0:1],
                              v[:, 1:2], per)
        r, b, a, fp = v[:, 2], v[:, 3], v[:, 4], v[:, col["fp"]]
        if eccentric:
            k, h, _, _ = _ecc_orbit_from_v(v, ik=col["secosw"])
            orb = dict(secosw=k, sesinw=h)
        elif fixed:
            k, h, orb = kf, hf, dict(secosw=kf, sesinw=hf)
        else:
            k, h, orb = 0.0, 0.0, {}
        delay = (None if rstar is None
                 else light_travel_delay(a, b, rstar, k, h)[:, None])
        if timing == "occultation":
            # the time since mid-transit, which the photometry takes: the
            # occultation is (1/2 + d_occ) P + delay after it, and a datum
            # near a transit was centred (1/2 + dev_ref) P_ref earlier, so
            # what is added there is small (exactly the delay and
            # (1/2 + d_occ) p_off on a circular or fixed orbit)
            d_occ = (occultation_offset_dev(k, h)[:, None] if eccentric
                     else dev_ref)
            tau = (tau + (d_occ - dev_ref) * period_ref
                   + (0.5 + d_occ) * v[:, 1:2]
                   + x[2][None, :] * ((0.5 + dev_ref) * period_ref))
            if delay is not None:
                tau = tau + delay
            tau = tau - per * mx.round(tau / per)
        ecl = flux_dev_from_tau(
            tau if delay is None else tau - delay, period, a, b, r,
            transittype="secondary", fp=fp, **exp_kw, **orb)
        dev = ecl - fp[:, None]
        if both:
            q = v[:, iq:iq + n_q]
            if limb_dark == "quadratic":
                u1, u2 = q_to_u(q[:, 0], q[:, 1])
                ld = dict(u1=u1, u2=u2)
            else:
                ld = dict(limb_dark=limb_dark, u=_w_from_q(limb_dark, q))
            if limb_dark != "quadratic":
                ld["large_occultor"] = large_occultor
            dev = dev + flux_dev_from_tau(tau, period, a, b, r, **exp_kw,
                                          **ld, **orb)
        return v[:, -1:] + dev / (1.0 + fp[:, None])

    return flux_dev_fn


@dataclass
class QuadTransitTarget:
    """Synthetic quadratic-LD transit-fitting problem (anvil-ready)."""

    target: object                # anvil.TransformedLogDensity
    transform: object             # anvil.Transform
    loglike: object               # anvil.ChunkedGaussianLogLike
    truth_model: np.ndarray       # (8,) true params, model units
    t_ref: float
    t_model: np.ndarray
    y: np.ndarray


def make_target(
    n_data: int = 100_000,
    yerr: float = 5e-4,
    seed: int = 0,
    policy=None,
    baseline_days: float = 90.0,
    analytic_vjp: bool = True,
    core: str = "metal",
):
    """Build the synthetic problem in well-conditioned units.

    Absolute BJD-like times (~2.457e6 days) are generated and reduced in
    float64 on the CPU; only per-orbit residuals, orbit numbers, and
    baseline-subtracted fluxes ever reach float32.
    """
    engine, ChunkedGaussianLogLike = import_engine()

    rng = np.random.default_rng(seed)

    t_ref = 2_457_000.0
    t_abs = t_ref + np.sort(rng.uniform(0.0, baseline_days, size=n_data))
    t_model = t_abs - t_ref

    # truth: warm-Jupiter-ish, quadratic LD via Kipping q
    u1_true, u2_true = 0.40, 0.25
    q1_true, q2_true = u_to_q_np(u1_true, u2_true)
    truth = np.array([
        1.2345,       # t0 [days since t_ref]
        3.456,        # period [days]
        0.10,         # r
        0.30,         # b
        8.80,         # a/R*
        float(q1_true),
        float(q2_true),
        1.0,          # baseline flux
    ])

    # generate data through the model itself, in float64 on the CPU
    t0_ref = float(truth[0]) - 0.009
    period_ref = float(truth[1]) + 0.0005
    truth_model = np.array([
        truth[0] - t0_ref, truth[1] - period_ref,
        truth[2], truth[3], truth[4], truth[5], truth[6],
        truth[7] - 1.0,
    ])
    x64 = epoch_center_times(t_model, t0_ref=t0_ref, period_ref=period_ref)
    model_fn = make_quad_transit_flux(period_ref=period_ref,
                                      analytic_vjp=analytic_vjp, core=core)
    with mx.stream(mx.cpu):
        dev_true = np.array(
            model_fn(mx.array(truth_model[None, :], dtype=mx.float64),
                     mx.array(x64, dtype=mx.float64))[0],
            dtype=np.float64,
        )
    y = 1.0 + dev_true + yerr * rng.standard_normal(n_data)
    y_fit = y - 1.0
    yerr_arr = np.full(n_data, yerr)

    transform = engine.Transform([
        engine.ParamSpec("t0_off", lo=-0.5, hi=0.5,
                            report_offset=t_ref + t0_ref),
        engine.ParamSpec("p_off", lo=-0.05, hi=0.05,
                            report_offset=period_ref),
        engine.ParamSpec("r", lo=0.01, hi=0.5),
        engine.ParamSpec("b", lo=0.0, hi=0.9),
        engine.ParamSpec("a", lo=2.0, hi=50.0),
        engine.ParamSpec("q1", lo=0.0, hi=1.0),
        engine.ParamSpec("q2", lo=0.0, hi=1.0),
        engine.ParamSpec("df0", lo=-0.01, hi=0.01, report_offset=1.0),
    ])
    loglike = ChunkedGaussianLogLike(model_fn, x64, y_fit, yerr_arr, policy)
    target = engine.TransformedLogDensity(
        loglike, transform, model_log_prob_hi=loglike.hi)
    return QuadTransitTarget(
        target=target, transform=transform, loglike=loglike,
        truth_model=truth_model, t_ref=t_ref, t_model=t_model, y=y,
    )



# ---------------------------------------------------------------------------
# real-data entry point
# ---------------------------------------------------------------------------

#: default ParamSpec boxes, in model units. ``b`` reaches past 1 so
#: grazing geometries are inside the box; widen or narrow per target.
DEFAULT_BOUNDS = {
    "t0_off": (-0.5, 0.5), "p_off": (-0.05, 0.05),
    "r": (0.005, 0.5), "b": (0.0, 1.2), "a": (1.5, 200.0),
    "q1": (0.0, 1.0), "q2": (0.0, 1.0), "df0": (-0.01, 0.01),
    "secosw": (-0.95, 0.95), "sesinw": (-0.95, 0.95),
    "q3": (0.0, 1.0), "q4": (0.0, 1.0), "q5": (0.0, 1.0),
    # a spotted star: every spot's (lon, sinlat, rad, contrast) -- a key
    # here covers spots 1..K, a numbered one (``"lon2"``) a single spot --
    # and the star's (cos_istar, lam); prot has no default box
    "lon": (-180.0, 180.0), "sinlat": (-1.0, 1.0), "rad": (1.0, 30.0),
    "contrast": (0.0, 1.0), "cos_istar": (0.0, 1.0), "lam": (-180.0, 180.0),
    # a secondary eclipse: the mid-occultation offset and the planet's
    # flux ratio
    "tocc_off": (-0.5, 0.5), "fp": (0.0, 0.01),
    # a moon: the node's box holds a coplanar moon (node 0) and leaves out
    # its mirror (node + 180, phase + 180), which gives the same light
    # curve; moon_p_off has no default box, nor (vernier coordinates)
    # moon_orbits
    "moon_r": (0.0, 1.0), "moon_a": (2.0, 100.0), "moon_q": (0.0, 0.2),
    "cos_moon_inc": (-1.0, 1.0), "moon_node": (-90.0, 90.0),
    "moon_phase": (-180.0, 180.0), "moon_secosw": (-0.95, 0.95),
    "moon_sesinw": (-0.95, 0.95), "moon_advance": (0.0, 1.0),
}


@dataclass
class TransitTarget:
    """A fitting problem over REAL data, ready for anvil.

    ``target`` is the TransformedLogDensity to sample; ``x64`` and
    ``y_fit`` are the conditioned inputs (epoch-centered times, flux minus
    one) should a different likelihood -- an anvil-gp GP over the same
    mean function, say -- want to wrap the same model.
    """

    target: object                # anvil.TransformedLogDensity
    transform: object             # anvil.Transform
    loglike: object               # ChunkedGaussianLogLike (maybe penalized)
    model_fn: object              # the batched (v, x) -> flux deviation, v
                                  # in the sampled coordinates
    x64: np.ndarray               # (2, n) epoch-centered times; (3, n)
                                  # with spots, a moon or
                                  # timing="occultation"
    y_fit: np.ndarray             # y - 1
    yerr: np.ndarray
    t_ref: float                  # float64 time origin subtracted first
    t0_ref: float                 # t0 reference (model units, from t_ref)
    period_ref: float
    param_names: list
    eccentric: bool
    limb_dark: str = "quadratic"
    n_spots: int = 0
    #: the time (input system) the spots' longitudes refer to; None unspotted
    spot_epoch: float | None = None
    #: pass to ``anvil.run(..., compile_step=)``: a spotted model, or one
    #: with a moon, is evaluated eagerly and raises under ``mx.compile``
    compile_step: bool = True
    #: "primary", "secondary" or "both"
    transittype: str = "primary"
    #: the sampled time: "transit" (t0_off) or "occultation" (tocc_off);
    #: t0_ref is then that event's reference
    timing: str = "transit"
    #: with a moon, its period's reference [days] (moon_p_off's origin)
    moon_period_ref: float | None = None
    #: with a moon, how its period is sampled: "offset" (moon_p_off) or
    #: "vernier" (moon_advance, moon_orbits; gradient-free samplers only)
    moon_period_coords: str = "offset"
    #: with vernier coordinates, the map (a ``VernierMoonPeriod``)
    moon_vernier: object = None
    #: the sampled coordinates: "native" (r, b, a) or "fathom" (log_depth,
    #: zeta, log_t14; ``elome.fathom``)
    coords: str = "native"
    #: with fathom coordinates, the box of ln rho* [kg m^-3]
    log_rho_box: tuple | None = None
    #: with fathom coordinates, the priors on r, b and log_rho (bound to
    #: their boxes). The likelihood applies them, so ``transform.priors``
    #: does not list them; None in native coordinates
    fathom_priors: dict | None = None

    def coords_log_density(self, v) -> mx.array:
        """What the sampled coordinates add to a log-likelihood of the
        model, at model-space ``v`` (n_chains, d), an ``mx.array``.

        In fathom coordinates: log |det d(r, b, ln rho*) / d(log_depth,
        zeta, log_t14)| plus the priors on r, b and ln rho*, and -inf
        outside their boxes or where a point has no geometry. In native
        coordinates: 0 (``transform`` holds every box and prior). A
        likelihood of your own over ``model_fn`` (a Gaussian process, say)
        adds this to stay correct in either coordinates.
        """
        if self.coords != "fathom":
            return mx.zeros(v.shape[:1], dtype=v.dtype)
        return self.loglike.coords_log_density(v)

    def _q_names(self) -> list:
        return [n for n in self.param_names
                if n[:1] == "q" and n[1:].isdigit()]

    def model_params(self, t0, period, **kw):
        """Physical values -> the model-space vector the sampler uses.

        Handles the offset parameters so callers never have to remember
        which reference is subtracted from what. ``t0`` is the sampled
        event's mid-time: mid-occultation for ``timing="occultation"``.
        With a moon, ``moon_per=`` (days) gives ``moon_p_off``, or in
        vernier coordinates ``moon_advance`` and ``moon_orbits`` (at the
        middle of its plateau). In fathom coordinates give r, b and a (or
        ``log_rho``, ln rho* in kg m^-3) as usual, with 0 < b < 1 + r;
        they are converted to ``log_depth``, ``zeta`` and ``log_t14``.
        """
        vals = dict(kw)
        if self.coords == "fathom" and not any(
                k in vals for k in ("log_depth", "zeta", "log_t14")):
            from .fathom import physical_to_fathom
            missing = [k for k in ("r", "b") + tuple(self._q_names())
                       if k not in vals]
            if missing or ("a" in vals) == ("log_rho" in vals):
                raise ValueError("fathom coordinates from physical values need "
                                 f"r, b, {', '.join(self._q_names())} and one "
                                 "of a or log_rho"
                                 + (f"; missing {missing}" if missing else ""))
            q = np.array([float(vals.pop(k)) for k in self._q_names()])
            size = {"a": vals.pop("a")} if "a" in vals else {
                "log_rho": vals.pop("log_rho")}
            vals["log_depth"], vals["zeta"], vals["log_t14"] = (
                float(x) for x in physical_to_fathom(
                    float(vals.pop("r")), float(vals.pop("b")), float(period),
                    q, limb_dark=self.limb_dark, **size))
            for k in self._q_names():
                vals[k] = float(q[self._q_names().index(k)])
        vals[self.param_names[0]] = float(t0) - self.t_ref - self.t0_ref
        vals["p_off"] = float(period) - self.period_ref
        if "moon_per" in vals:
            if self.moon_period_ref is None:
                raise ValueError("moon_per= is for a target with a moon")
            mper = float(vals.pop("moon_per"))
            if self.moon_vernier is not None:
                vals["moon_advance"], vals["moon_orbits"] = \
                    self.moon_vernier.to_vernier(period, mper)
            else:
                vals["moon_p_off"] = mper - self.moon_period_ref
        vals.setdefault("df0", 0.0)
        missing = [n for n in self.param_names if n not in vals]
        if missing:
            raise ValueError(f"missing parameters: {missing}")
        return np.array([float(vals[n]) for n in self.param_names])

    def physical(self, v) -> dict:
        """Model-space vectors ``v`` (..., d) -> a dict of float64 arrays:
        every parameter by name, plus the sampled event's time in the input
        system (``t0``, or ``tocc`` with ``timing="occultation"``), the
        ``period``, and r, b, a and ``log_rho`` (ln rho* in kg m^-3, from
        Kepler's third law with the planet's mass neglected). In fathom
        coordinates r, b and a come from the map (``elome.fathom``);
        draws pass through ``tt.transform.model_np`` first."""
        from .fathom import fathom_to_physical, log_rho_from_a
        v = np.asarray(v, np.float64)
        col = {n: v[..., i] for i, n in enumerate(self.param_names)}
        out = dict(col)
        first = self.param_names[0]
        out["tocc" if first == "tocc_off" else "t0"] = \
            self.t_ref + self.t0_ref + col[first]
        out["period"] = self.period_ref + col["p_off"]
        if self.coords == "fathom":
            q = np.stack([col[k] for k in self._q_names()], axis=-1)
            out["r"], out["b"], out["a"], out["log_rho"], _ = fathom_to_physical(
                col["log_depth"], col["zeta"], col["log_t14"], out["period"],
                q, limb_dark=self.limb_dark)
        else:
            out["log_rho"] = log_rho_from_a(col["a"], out["period"])
        return out

    def moon_periods(self, v) -> np.ndarray:
        """The moon's period [days] of model-space vectors ``v`` (..., d),
        either coordinates (float64 numpy)."""
        if self.moon_period_ref is None:
            raise ValueError("moon_periods is for a target with a moon")
        v = np.asarray(v, np.float64)
        col = {n: i for i, n in enumerate(self.param_names)}
        if self.moon_vernier is None:
            return self.moon_period_ref + v[..., col["moon_p_off"]]
        return self.moon_vernier.moon_period(v[..., col["p_off"]],
                                             v[..., col["moon_advance"]],
                                             v[..., col["moon_orbits"]])

    @property
    def moon_period_box(self) -> tuple:
        """The moon period's prior box (min, max) [days], at the reference
        planet period in vernier coordinates."""
        if self.moon_period_ref is None:
            raise ValueError("moon_period_box is for a target with a moon")
        if self.moon_vernier is not None:
            return self.moon_vernier.period_box()
        lo, hi = self.transform.specs[self.param_names.index("moon_p_off")].lo, \
            self.transform.specs[self.param_names.index("moon_p_off")].hi
        return self.moon_period_ref + lo, self.moon_period_ref + hi


def make_transit_target(t, y, yerr, t0_guess, period_guess,
                        eccentric: bool = False, bounds=None, policy=None,
                        core: str = "metal", strength: float = 1e6,
                        limb_dark: str = "quadratic", n_spots: int = 0,
                        exp_time: float = 0.0, integration: str = "contact",
                        n_gl: int = 5, spot_epoch=None,
                        relative: bool = True, n_sub: int = 1,
                        transittype: str = "primary", timing: str = "transit",
                        ecc=None, w=None, rstar=None, moon: bool = False,
                        moon_period_guess=None, moon_eccentric: bool = False,
                        moon_period_coords: str = "offset",
                        coords: str = "native", priors=None):
    """Build an anvil fitting problem from REAL photometry.

    ``core`` is "metal" (default: fused fp32 kernels, falling back to the
    analytic graph off the GPU), "analytic" (alias "graph") or "autodiff",
    for circular and eccentric models alike.

    This is the entry point for real photometry. It owns
    the conditioning that the float32 sampling path depends on, so a
    caller never has to rediscover it:

    * absolute times are reduced by a float64 ``t_ref`` and then turned
      into (per-orbit residual, orbit number) by ``epoch_center_times``
      -- raw BJD cannot survive float32 (0.25 d ulp at 2.457e6);
    * flux is fit as ``y - 1`` so the graph carries O(depth) numbers;
    * ``t0_guess``/``period_guess`` become the references the sampler
      perturbs around, and ``report_offset`` puts the reported values back
      on the original time system;
    * for ``eccentric=True`` the joint-constraint barrier is attached.
      Elómë clamps every numerical hazard, so an unphysical geometry
      otherwise returns an ordinary finite log-likelihood and the chain
      samples an improper posterior in silence -- omitting the barrier is
      the single easiest way to get a wrong eccentric fit.

    Args:
        t, y, yerr: photometry, any consistent time system; y normalized
            to ~1 out of transit.
        t0_guess, period_guess: references in the SAME system as ``t``.
            They need only be good to the width of the ``t0_off``/``p_off``
            boxes (0.5 d and 0.05 d by default). With
            ``timing="occultation"`` ``t0_guess`` is a mid-occultation time.
        eccentric: 10-parameter model with (sqrt(e) cos w, sqrt(e) sin w)
            instead of the 8-parameter circular one.
        limb_dark: "quadratic" (Kipping's q1, q2) or a hybrid law,
            "hybrid2" | "hybrid4" | "hybrid5", sampled through its q prior
            (q1..qn, uniform on the law's physical profiles); see
            ``transit_param_names`` for the vector's order.
        n_spots: K > 0 fits a spotted star (hybrid laws only): K spots of
            (lonj, sinlatj, radj, contrastj) and the star's (prot,
            cos_istar, lam). ``prot`` has no default box: give one in
            ``bounds``. Spots are interchangeable, so the posterior has K!
            relabelled copies; sort the draws afterwards (by longitude, say).
            Run anvil with ``compile_step=target.compile_step`` (False): a
            spotted model is evaluated eagerly.
        exp_time, integration, n_gl, n_sub: an exposure time (in t's
            units) and its rule, for hybrid laws, eclipses and moons:
            ``n_gl`` nodes per piece for "contact", ``n_sub`` for
            "supersample" (``make_hybrid_transit_flux``,
            ``make_eclipse_flux``, ``make_moon_transit_flux``).
        spot_epoch: when the spots' longitudes are measured (t's system);
            default the predicted mid-transit nearest the data's middle,
            which keeps the star's float32 phase accurate.
        relative: with spots, model the flux relative to the spotted
            star's own level (True, for data normalised to their
            out-of-transit level) or to the unspotted star (False); see
            ``make_hybrid_transit_flux``.
        bounds: per-parameter (lo, hi) overrides on DEFAULT_BOUNDS (a spot
            field, ``"rad"``, covers every spot; ``"rad2"`` one). The
            defaults cap r at 0.5, b at 1.2 and a at 200; an occultor
            larger than the star (a white-dwarf host) needs them widened,
            e.g. ``{"r": (1.0, 12.0), "b": (0.0, 13.0), "a": (1.5, 1000.0)}``.
            The model takes any r > 0. Beyond r = 1 the quadratic law's
            fp32 error grows ~ r^2, while a hybrid law stays at fp32
            rounding (an upper bound above 1 builds in its large-occultor
            form); a spotted star loses fp32 accuracy there. See the docs
            on occultors larger than the star.
        policy: the anvil ``PrecisionPolicy`` of the chunked float32
            likelihood (None: anvil's default).
        core: as above.
        strength: barrier weight for the eccentric constraints.
        transittype: "primary" (a transit), "secondary" (a secondary
            eclipse alone: no limb darkening) or "both" (a transit and an
            eclipse sharing the orbit); an eclipse adds the planet's flux
            ratio ``fp``, and y is normalised to the star and planet
            together out of any event (``make_eclipse_flux``). Spherical,
            unspotted planets.
        timing: with an eclipse, the time that is sampled: "transit"
            (``t0_off``) or "occultation" (``tocc_off``, about
            ``t0_guess`` taken as a mid-occultation time).
        ecc, w: with an eclipse, a fixed orbit (w in degrees) instead of a
            circular (default) or sampled (``eccentric=True``) one; the
            eccentric barrier is attached for it too.
        rstar: with an eclipse, the star's radius in solar radii: adds the
            light-travel time across the orbit to the occultation time
            (``eclipse.light_travel_delay``). None leaves it out.
        moon, moon_period_guess, moon_eccentric: fit a planet with a moon
            (``make_moon_transit_flux``; either law, a primary transit of
            an unspotted star), its period sampled as ``moon_p_off`` about
            ``moon_period_guess`` (days, required), which has no default
            box: give one in ``bounds``. ``moon_eccentric`` samples the
            moon's (moon_secosw, moon_sesinw) too. The node's default box
            leaves out the moon's mirror image (see DEFAULT_BOUNDS). Run
            anvil with ``compile_step=target.compile_step`` (False).
        moon_period_coords: "offset" (default: ``moon_p_off``) or
            "vernier": the period as (``moon_advance``, ``moon_orbits``),
            Hippke & Heller's (2026) vernier coordinates, which turn the
            period's aliases into neighbouring plateaus
            (``VernierMoonPeriod``). Give ``bounds={"moon_orbits": (n_lo,
            n_hi)}``, whole numbers (``vernier_moon_period`` from a period
            range); ``moon_advance``'s box is fixed at [0, 1). The prior
            stays uniform in the moon's period. FOR
            GRADIENT-FREE SAMPLERS ONLY (ensemble, SMC, nested sampling):
            the target is marked ``supports_grad=False``.
        coords: "native" (default: r, b, a) or "fathom": the transit's
            depth, chord and duration, ``log_depth``, ``zeta`` and
            ``log_t14``, in place of r, b and a (``elome.fathom``), for a
            circular primary transit of an unspotted star without a moon.
            The prior stays exact: the target adds log |det d(r, b, ln
            rho*) / d(log_depth, zeta, log_t14)| and imposes the boxes on r,
            b and ln rho* at the mapped values, so it is uniform in r, b and
            ln rho* (the native target is uniform in a instead). Bound ln
            rho* with ``bounds={"log_rho": (lo, hi)}`` (rho* in kg m^-3);
            the default is the a box at ``period_guess``. The coordinates
            have no box of their own, and r's must stay below 1. Built for
            ensemble samplers; with HMC, sample the native parameters.
        priors: anvil ``Prior`` objects by parameter, in model units, on
            each parameter's box: e.g. ``{"a": anvil.LogUniform()}``. In
            fathom coordinates ``r``, ``b`` and ``log_rho`` take one, e.g.
            ``{"log_rho": anvil.Gaussian(7.25, 0.3)}``, evaluated at the
            mapped values; the fathom coordinates themselves take none.
    """
    engine, ChunkedGaussianLogLike = import_engine()
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    yerr = (np.full(t.size, float(yerr), dtype=np.float64)
            if np.ndim(yerr) == 0 else np.asarray(yerr, dtype=np.float64))
    if not (t.shape == y.shape == yerr.shape):
        raise ValueError(f"t, y, yerr must match in shape; got {t.shape}, "
                         f"{y.shape}, {yerr.shape}")
    if t.size == 0:
        raise ValueError("no data points")
    if not np.all(np.isfinite(t) & np.isfinite(y) & np.isfinite(yerr)):
        raise ValueError("t, y and yerr must all be finite "
                         "(mask your data before fitting)")
    if np.any(yerr <= 0.0):
        raise ValueError("yerr must be positive")
    if np.any(np.diff(t) < 0.0):
        order = np.argsort(t)
        t, y, yerr = t[order], y[order], yerr[order]

    # float64 host conditioning, in the order that matters
    t_ref = float(np.floor(t.min()))
    t_model = t - t_ref
    t0_ref = float(t0_guess) - t_ref
    period_ref = float(period_guess)
    x64 = epoch_center_times(t_model, t0_ref=t0_ref, period_ref=period_ref)
    y_fit = y - 1.0

    hybrid = limb_dark != "quadratic"
    names = transit_param_names(limb_dark, eccentric, n_spots,
                                transittype=transittype, timing=timing,
                                moon=moon, moon_eccentric=moon_eccentric,
                                moon_period_coords=moon_period_coords,
                                coords=coords)
    fathom = coords == "fathom"
    eclipse = transittype != "primary"
    vernier = moon_period_coords == "vernier"
    if vernier and "moon_advance" in (bounds or {}):
        raise ValueError("moon_advance's box is fixed at [0, 1): a narrower one "
                         "would cut the moon's period prior into separate "
                         "intervals, one per plateau; bound the period with "
                         "bounds={'moon_orbits': (n_lo, n_hi)} instead")
    if vernier and "moon_orbits" not in (bounds or {}):
        raise ValueError("moon_period_coords='vernier' needs bounds={'moon_orbits': "
                         "(n_lo, n_hi)}, whole numbers of moon orbits per planet "
                         "orbit; elome.anvil.vernier_moon_period gives them from "
                         "a range of moon periods")
    if moon and moon_period_guess is None:
        raise ValueError("a fit with a moon needs moon_period_guess= (days)")
    if not moon and moon_period_guess is not None:
        raise ValueError("moon_period_guess= is for a fit with a moon "
                         "(moon=True)")
    if not eclipse and (ecc is not None or w is not None or rstar is not None):
        raise ValueError("ecc=, w= and rstar= are for a fit with a secondary "
                         "eclipse (transittype='secondary' or 'both')")
    if (hybrid or eclipse or moon) and core != "metal":
        raise ValueError("core selects the quadratic transit's implementation; "
                         "a hybrid law, an eclipse or a moon has one of its "
                         "own")
    if not (hybrid or eclipse or moon) and exp_time:
        raise ValueError("exp_time needs a hybrid law or an eclipse here; the "
                         "quadratic transit targets are instantaneous")
    bounds = dict(bounds or {})
    log_rho_box = None
    if fathom:
        own = [k for k in _FATHOM if k in bounds]
        if own:
            raise ValueError(f"{own}: fathom coordinates have no box of their "
                             "own; bound r, b and log_rho (or a) instead")
        if "log_rho" in bounds and "a" in bounds:
            raise ValueError("bound the orbit's size by log_rho or by a, not "
                             "both")
        log_rho_box = bounds.pop("log_rho", None)
    elif "log_rho" in bounds:
        raise ValueError("bounds['log_rho'] is for coords='fathom'; the "
                         "native model samples a")
    # fathom coordinates take their physical boxes from r, b and a's
    box_names = names[:2] + ["r", "b", "a"] + names[5:] if fathom else names
    lims = _param_bounds(box_names, bounds)
    if fathom:
        from .fathom import log_rho_from_a
        if not 0.0 < lims["r"][1] < 1.0:
            raise ValueError("coords='fathom' needs r < 1: give r a box "
                             f"below 1; got {lims['r']}")
        if log_rho_box is None:
            log_rho_box = tuple(float(log_rho_from_a(x, period_ref))
                                for x in lims["a"])
        log_rho_box = (float(log_rho_box[0]), float(log_rho_box[1]))
        if not log_rho_box[1] > log_rho_box[0]:
            raise ValueError(f"log_rho's box must be (lo, hi), lo < hi; got "
                             f"{log_rho_box}")
    priors = dict(priors or {})
    known = set(names) - set(_FATHOM) | ({"r", "b", "log_rho"} if fathom else set())
    unknown = [k for k in priors if k not in known]
    if unknown:
        raise ValueError(f"priors on {unknown}: expected some of "
                         f"{sorted(known)}"
                         + ("; in fathom coordinates the orbit's size takes "
                            "its prior as log_rho" if fathom else ""))
    vern = None
    if vernier:
        n_lo, n_hi = lims["moon_orbits"]
        if not (float(n_lo).is_integer() and float(n_hi).is_integer()
                and 1 <= n_lo <= n_hi):
            raise ValueError("bounds['moon_orbits'] must be whole numbers "
                             f"1 <= n_lo <= n_hi; got {(n_lo, n_hi)}")
        n_lo, n_hi = int(n_lo), int(n_hi)
        lims["moon_orbits"] = (float(n_lo), float(n_hi + 1))   # n = floor(.)
        vern = VernierMoonPeriod(float(period_guess), float(moon_period_guess),
                                 n_lo, n_hi)
    if timing == "occultation":
        # each datum about the nearer event: a transit's float32 times as
        # well resolved as in a transit-timed model (make_eclipse_flux)
        dev_ref = 0.0 if ecc is None else occultation_offset_dev(*_fixed_orbit(ecc, w))
        x64 = occultation_center_times(t_model, t0_ref, period_ref, dev_ref)
    if n_spots:
        # the star's clock: each point's time since spot_epoch, reduced in
        # float64 like the planet's
        if spot_epoch is None:
            mid = 0.5 * (t_model.min() + t_model.max())
            ep = t0_ref + round((mid - t0_ref) / period_ref) * period_ref
        else:
            ep = float(spot_epoch) - t_ref
        x64 = np.vstack([x64, (t_model - ep)[None, :]])
        spot_epoch = t_ref + ep
    if moon:
        from .moons import moon_turns_ref
        x64 = np.vstack([x64, moon_turns_ref(x64[1], period_ref,
                                             float(moon_period_guess))[None, :]])
    report = {names[0]: t_ref + t0_ref, "p_off": period_ref, "df0": 1.0}
    if moon and not vernier:
        report["moon_p_off"] = float(moon_period_guess)

    def _spec(n):
        kw = {"report_offset": report[n]} if n in report else {}
        if n in priors:
            kw["prior"] = priors[n]
        if fathom and n in _FATHOM:
            return engine.ParamSpec(n, **kw)          # unbounded
        return engine.ParamSpec(n, lo=lims[n][0], hi=lims[n][1], **kw)

    transform = engine.Transform([_spec(n) for n in names])

    if moon:
        model_fn = make_moon_transit_flux(
            period_ref, float(moon_period_guess), limb_dark, eccentric=eccentric,
            moon_eccentric=moon_eccentric, exp_time=exp_time,
            integration=integration, n_gl=n_gl, n_sub=n_sub,
            large_occultor=lims["r"][1] > 1.0,
            moon_period_coords=moon_period_coords,
            moon_orbits=(vern.n_lo, vern.n_hi) if vernier else None)
    elif eclipse:
        model_fn = make_eclipse_flux(
            period_ref, transittype, limb_dark, eccentric=eccentric, ecc=ecc,
            w=w, timing=timing, rstar=rstar, exp_time=exp_time,
            integration=integration, n_gl=n_gl, n_sub=n_sub,
            large_occultor=lims["r"][1] > 1.0)
    elif hybrid:
        model_fn = make_hybrid_transit_flux(
            period_ref, limb_dark, eccentric=eccentric, n_spots=n_spots,
            exp_time=exp_time, integration=integration, n_gl=n_gl,
            n_sub=n_sub, relative=relative, large_occultor=lims["r"][1] > 1.0)
    elif eccentric:
        model_fn = make_ecc_transit_flux(period_ref=period_ref, core=core)
    else:
        model_fn = make_quad_transit_flux(period_ref=period_ref, core=core)
    loglike = ChunkedGaussianLogLike(model_fn, x64, y_fit, yerr, policy)
    if eccentric:
        ik = names.index("secosw")
        loglike = PenalizedLogLike(
            loglike, lambda v: ecc_constraint_penalty(v, strength=strength,
                                                      ik=ik))
    elif ecc is not None:
        kf, hf = _fixed_orbit(ecc, w)
        loglike = PenalizedLogLike(
            loglike, lambda v: _fixed_orbit_penalty(v, kf, hf, strength))
    if vernier:
        ip, ia, io = (names.index(k) for k in ("p_off", "moon_advance", "moon_orbits"))
        loglike = PenalizedLogLike(
            loglike, lambda v: vern.log_weight(v[:, ip], v[:, ia], v[:, io]))
    fathom_priors = None
    if fathom:
        boxes = {"r": lims["r"], "b": lims["b"], "log_rho": log_rho_box}
        fathom_priors = {k: p.bind(*boxes[k], k)
                         for k, p in priors.items() if k in boxes}
        loglike = FathomLogLike(loglike, names, period_ref, limb_dark, boxes,
                                fathom_priors)
        # the exposed model takes the sampled vector, like everything else
        model_fn = _FathomModel(model_fn, loglike)
    target = engine.TransformedLogDensity(
        loglike, transform, model_log_prob_hi=loglike.hi,
        supports_grad=not vernier)
    return TransitTarget(
        target=target, transform=transform, loglike=loglike,
        model_fn=model_fn, x64=x64, y_fit=y_fit, yerr=yerr, t_ref=t_ref,
        t0_ref=t0_ref, period_ref=period_ref, param_names=list(names),
        eccentric=eccentric, limb_dark=limb_dark, n_spots=int(n_spots),
        spot_epoch=spot_epoch if n_spots else None,
        compile_step=not (n_spots or moon), transittype=transittype,
        timing=timing,
        moon_period_ref=float(moon_period_guess) if moon else None,
        moon_period_coords=moon_period_coords, moon_vernier=vern,
        coords=coords, log_rho_box=log_rho_box, fathom_priors=fathom_priors)


def _param_bounds(names, bounds) -> dict:
    """(lo, hi) per name: ``bounds`` by name, then by spot field (``"rad"``
    for every ``"radj"``), then DEFAULT_BOUNDS likewise."""
    bounds = dict(bounds or {})
    family = {n: n.rstrip("0123456789") for n in names}
    known = set(names) | {family[n] for n in names if family[n] in _SPOT_FIELDS}
    for k in bounds:
        if k not in known:
            raise ValueError(f"unknown parameter {k!r}; expected "
                             f"{sorted(known)}")
    lims = {}
    for n in names:
        f = family[n] if family[n] in _SPOT_FIELDS else None
        for src in (bounds, DEFAULT_BOUNDS):
            if n in src or (f and f in src):
                lims[n] = tuple(src[n] if n in src else src[f])
                break
        else:
            raise ValueError(f"{n!r} has no default box: pass bounds="
                             f"{{{n!r}: (lo, hi)}}")
    return lims


# ---------------------------------------------------------------------------
# synthetic targets (injection-recovery)
# ---------------------------------------------------------------------------

PARAM_NAMES_ECC = ["t0_off", "p_off", "r", "b", "a", "q1", "q2",
                   "secosw", "sesinw", "df0"]

#: numerical validity ceiling of the solve (the Markley + one-refinement
#: scheme holds |dE| <= 4.1e-7 at e = 0.999).
E_MAX_NUMERICAL = 0.999


def _shrink_kh(k_raw, h_raw, e_max: float = E_MAX_NUMERICAL):
    """(k, h, e): (secosw, sesinw) shrunk radially onto the disc of radius
    sqrt(e_max), the denominator set to 1 where inactive (the
    masked-division rule)."""
    e_raw = k_raw * k_raw + h_raw * h_raw
    big = e_raw > e_max
    den = mx.where(big, e_raw, mx.ones_like(e_raw))
    sc = mx.where(big, mx.sqrt(e_max / den), mx.ones_like(e_raw))
    k, h = k_raw * sc, h_raw * sc
    return k, h, k * k + h * h


def _ecc_orbit_from_v(v, e_max: float = E_MAX_NUMERICAL, ik: int = 7):
    """Sampler coordinates -> (k, h, ci, e) for the anchored orbit.

    (secosw, sesinw) is shrunk radially onto the disc of radius
    sqrt(e_max) so the solve never sees an unsupported eccentricity; the
    *physical* limits (periastron clearance, cos i <= 1) are a prior
    concern and live in ``ecc_constraint_penalty``, not here. The shrink
    denominator is set to 1 where inactive rather than floored, per the
    masked-division rule. ``ik`` is secosw's column (sesinw follows it).
    """
    k, h, e = _shrink_kh(v[:, ik], v[:, ik + 1], e_max)
    # floor before the sqrt: d(sqrt)/de is infinite at e == 0, and
    # h * inf = NaN there. e = 0 is an interior point of the disc.
    sq = mx.sqrt(mx.maximum(e, 1e-30))
    esw = h * sq                                   # e sin w, division-free
    b, a = v[:, 3], v[:, 4]
    # b = (a cos i) (1 - e^2) / (1 + e sin w)  =>  cos i = b (1 + e sin w) / (a (1 - e^2))
    from .anchored import cos_inc_from_b
    ci = cos_inc_from_b(a, b, e, esw, e_max)
    return k, h, ci, e


def _huber(c, delta: float = 1.0):
    """One-sided Huber violation: 0 for c <= 0, c^2 near the boundary,
    linear beyond delta.

    A pure quadratic is the textbook HMC barrier, but here a far-outside
    proposal can drive a violation to O(1000) -- the projection onto the
    e_max disc sends 1 - e^2 to 0.002, which makes |cos i| explode -- and
    c^2 then contributes ~1e12 with ~1e11 gradients, collapsing the step
    size. Going linear past delta keeps the force bounded (2 delta) while
    never letting it vanish, so a chain thrown into the failure region is
    pushed back instead of either exploding or stalling.
    """
    x = mx.maximum(c, 0.0)
    return mx.where(x <= delta, x * x, delta * (2.0 * x - delta))


def ecc_constraint_penalty(v, strength: float = 1e6,
                           e_max: float = E_MAX_NUMERICAL,
                           ik: int = 7) -> mx.array:
    """Smooth barrier for the JOINT physical constraints that a box of
    ParamSpecs cannot express (returns <= 0, exactly 0 when feasible).

      * periastron clearance   a (1 - e) > 1 + r
      * a real inclination     |cos i| <= 1
      * the eccentricity disc  secosw^2 + sesinw^2 <= e_max

    Elómë clamps every numerical hazard, so an unphysical proposal
    otherwise returns an ordinary *finite* log-likelihood and the chain
    samples an improper posterior silently. A quadratic barrier is used
    rather than a -inf wall because hard walls make HMC diverge.

    The third term is what makes the barrier *escapable*. The model
    projects (secosw, sesinw) radially onto the e_max disc, so outside it
    the likelihood is exactly constant along the radial direction: a
    chain thrown into the corners of the +/-0.95 box (where e_raw reaches
    1.8) would sit on a plateau with no radial force pushing it back,
    only the ParamSpec sigmoid Jacobian. Penalising the UNPROJECTED
    e_raw restores a gradient that points inward.

    ``ik`` is secosw's column: 7 in the quadratic layout, later for a
    hybrid law's longer weight block (``transit_param_names``).
    """
    k, h, ci, e = _ecc_orbit_from_v(v, e_max, ik)
    r, a, b = v[:, 2], v[:, 4], v[:, 3]
    e_raw = v[:, ik] ** 2 + v[:, ik + 1] ** 2
    # e sin w of the PROJECTED orbit, as _ecc_orbit_from_v forms it (its
    # masked denominator is safe; re-deriving it here through
    # sqrt(e_max / max(e_raw, 1e-30)) gave NaN gradients in fp32 at e = 0,
    # the unused branch's backward squaring 1e-30 to 0)
    esw = h * mx.sqrt(mx.maximum(e, 1e-30))
    c_peri, c_inc = _orbit_residuals(r, a, b, e, esw)
    c_disc = (e_raw - e_max) / (1.0 + e_max)
    return -strength * (_huber(c_peri) + _huber(c_inc) + _huber(c_disc))


def _orbit_residuals(r, a, b, e, esw):
    """Periastron clearance and a real inclination as residuals, > 0 when
    violated. Each is DIMENSIONLESS and O(1): |cos i| - 1 would instead
    explode, because projecting onto the e_max disc drives 1 - e^2 to
    0.002 and cos i with it, contributing ~1e12 with ~1e11 gradients.
    Same zero set, same sign, bounded scale."""
    c_peri = ((1.0 + r) - a * (1.0 - e)) / (1.0 + r + a)
    c_inc = (b * (1.0 + esw) - a * (1.0 - e * e)) / (1.0 + b + a)
    return c_peri, c_inc


def _fixed_orbit_penalty(v, k, h, strength):
    """``ecc_constraint_penalty`` for a fixed orbit, (k, h) = sqrt(e)
    (cos w, sin w) Python floats: the periastron and inclination terms (the
    disc's is the caller's check of e)."""
    e = k * k + h * h
    c_peri, c_inc = _orbit_residuals(v[:, 2], v[:, 4], v[:, 3], e,
                                     h * math.sqrt(e))
    return -strength * (_huber(c_peri) + _huber(c_inc))


def make_ecc_transit_flux(period_ref: float, core: str = "metal"):
    """Engine-contract batched eccentric model, v = (n_chains, 10) with
    PARAM_NAMES_ECC and x = (2, m) epoch-centered times.

    Eccentricity is sampled as (sqrt(e) cos w, sqrt(e) sin w), whose
    e = 0 interior point a sampler genuinely visits; the transit-anchored
    orbit keeps float32 gradients accurate there (see anchored.py). Pair
    it with ``ecc_constraint_penalty`` — this function deliberately
    returns finite flux for unphysical geometries, exactly as the
    circular model does.
    """
    period_ref = float(period_ref)
    if core not in ("metal", "analytic", "graph", "autodiff"):
        raise ValueError(f"unknown core {core!r}; choose 'metal', "
                         "'analytic' (alias 'graph') or 'autodiff'")
    # the graph's photometric core: analytic backward (finite at every
    # contact, r = 1 included) unless the autodiff oracle is asked for
    graph_fn = _build_graph_ecc_model(period_ref,
                                      autodiff=core == "autodiff")
    if core != "metal":
        return graph_fn
    from .metal import _gpu_stream_active, make_model_core_metal, metal_available
    if not metal_available():
        return graph_fn
    from .anchored import pack_orbit_constants
    model_core = make_model_core_metal(period_ref)

    def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
        if (v.dtype == mx.float32 and x.dtype == mx.float32
                and _gpu_stream_active()):
            u1, u2 = q_to_u(v[:, 5], v[:, 6])
            k, h, ci, _ = _ecc_orbit_from_v(v)
            orb = pack_orbit_constants(k, h, ci)
            dev = model_core(x, v[:, 0], v[:, 1], v[:, 2], v[:, 4],
                             orb, u1, u2)
            return v[:, 9:10] + dev
        return graph_fn(v, x)

    return flux_dev_fn


def _build_graph_ecc_model(period_ref: float, autodiff: bool = False):
    """Same math in pure MLX graph ops: the fp64 / CPU verification path.
    The photometry is flux_dev_analytic (closed-form backward) unless
    ``autodiff``: flux_dev's reverse mode is NaN at r = 1, z = 0."""
    from .anchored import separation_anchored
    from .vjp import flux_dev_analytic
    phot = flux_dev if autodiff else flux_dev_analytic

    def flux_dev_fn(v: mx.array, x: mx.array) -> mx.array:
        dt, kk = x[0], x[1]
        t0_off, p_off = v[:, 0:1], v[:, 1:2]
        r, a = v[:, 2:3], v[:, 4:5]
        u1, u2 = q_to_u(v[:, 5:6], v[:, 6:7])
        df0 = v[:, 9:10]
        k, h, ci, _ = _ecc_orbit_from_v(v)
        period = period_ref + p_off
        tau = tau_from_epochs(dt[None, :], kk[None, :], t0_off, p_off, period)
        phi = (2.0 * np.pi) * tau / period
        z, front = separation_anchored(phi, k[:, None], h[:, None], a,
                                       ci[:, None])
        f = phot(z, r, u1, u2)
        return df0 + mx.where(front & (z < 1.0 + r), f, 0.0)

    return flux_dev_fn


class PenalizedLogLike:
    """``ChunkedGaussianLogLike`` plus a joint-constraint barrier.

    The engine's ParamSpecs are per-parameter boxes, so constraints that
    couple parameters have nowhere else to live; without this the chain
    samples an improper posterior with no error message.
    """

    def __init__(self, base, penalty):
        self.base = base
        self.penalty = penalty

    def __call__(self, v: mx.array) -> mx.array:
        return self.base(v) + self.penalty(v)

    def hi(self, v: mx.array) -> mx.array:
        # fp64 lives on the CPU (MLX has no fp64 on Metal); the base's hi
        # switches stream itself, the penalty must too
        with mx.stream(mx.cpu):
            return self.base.hi(v) + self.penalty(v.astype(mx.float64))

    def __getattr__(self, name):
        # __getattr__ runs for ANY attribute missing from the instance,
        # including lookups that happen before __init__ has assigned
        # `base` -- copy/deepcopy/unpickle all probe __deepcopy__,
        # __getstate__, __setstate__ on a bare object first. Delegating
        # those blindly recurses on `base` itself and raises
        # RecursionError where AttributeError is required.
        if name.startswith("__") or "base" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["base"], name)


class FathomLogLike:
    """A likelihood over the native vector (r, b, a), sampled in fathom
    coordinates (``elome.fathom``).

    Maps (log_depth, zeta, log_t14) to (r, b, a) and returns the base
    likelihood there plus log |det d(r, b, ln rho*) / d(log_depth, zeta,
    log_t14)|, plus any priors on r, b and ln rho*; -inf outside their
    boxes or where a point has no geometry. With the boxes alone the prior
    is uniform in r, b and ln rho*.
    """

    def __init__(self, base, names, period_ref, limb_dark, boxes, priors=None):
        self.base = base
        self.names = list(names)
        self.period_ref = float(period_ref)
        self.limb_dark = limb_dark
        self.ip = self.names.index("p_off")
        self.i0 = self.names.index("log_depth")
        iq = [i for i, n in enumerate(self.names) if n[:1] == "q" and n[1:].isdigit()]
        self.iq = (iq[0], iq[-1] + 1)
        self.boxes = {k: (float(lo), float(hi)) for k, (lo, hi) in boxes.items()}
        self.priors = dict(priors or {})
        # finite stand-ins where a point is rejected: the base never sees a
        # point without a geometry
        r_lo, r_hi = self.boxes["r"]
        self._safe = (0.5 * (r_lo + r_hi), 0.0, 10.0)

    def physical(self, v: mx.array):
        """(r, b, a, ln rho*, log_jac, ok) at model-space ``v``."""
        from .fathom import fathom_to_physical
        i0 = self.i0
        period = self.period_ref + v[:, self.ip]
        q = v[:, self.iq[0]:self.iq[1]]
        r, b, a, lr, lj = fathom_to_physical(v[:, i0], v[:, i0 + 1], v[:, i0 + 2],
                                             period, q, limb_dark=self.limb_dark)
        ok = mx.isfinite(lj)
        for k, x in (("r", r), ("b", b), ("log_rho", lr)):
            lo, hi = self.boxes[k]
            ok = ok & (x >= lo) & (x <= hi)
        return r, b, a, lr, lj, ok

    def _parts(self, v):
        """(native vector, log_jac + priors (0 where rejected), ok)."""
        i0 = self.i0
        r, b, a, lr, lj, ok = self.physical(v)
        rs, bs, as_ = self._safe
        cols = [mx.where(ok, r, rs), mx.where(ok, b, bs), mx.where(ok, a, as_)]
        vn = mx.concatenate([v[:, :i0], mx.stack(cols, axis=1), v[:, i0 + 3:]], axis=1)
        term = mx.where(ok, lj, 0.0)
        for k, x in (("r", r), ("b", b), ("log_rho", lr)):
            if k in self.priors:
                term = term + mx.where(ok, self.priors[k].log_pdf(x), 0.0)
        return vn, term, ok

    def native(self, v: mx.array) -> mx.array:
        """Model-space ``v`` -> the native vector (r, b, a in place of
        log_depth, zeta, log_t14); rejected points get finite stand-ins."""
        return self._parts(v)[0]

    def coords_log_density(self, v: mx.array) -> mx.array:
        """log_jac plus the priors on r, b and ln rho*; -inf where a point
        is rejected."""
        _, term, ok = self._parts(v)
        return mx.where(ok, term, -mx.inf)

    def _eval(self, v, base):
        vn, term, ok = self._parts(v)
        return mx.where(ok, base(vn) + term, -mx.inf)

    def __call__(self, v: mx.array) -> mx.array:
        return self._eval(v, self.base)

    def hi(self, v: mx.array) -> mx.array:
        # fp64 lives on the CPU (MLX has no fp64 on Metal)
        with mx.stream(mx.cpu):
            return self._eval(v.astype(mx.float64), self.base.hi)

    def __getattr__(self, name):
        # as PenalizedLogLike: never delegate before __init__ has run
        if name.startswith("__") or "base" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["base"], name)


class _FathomModel:
    """A native ``model_fn(v, x)`` taking fathom-coordinate vectors."""

    def __init__(self, base, fathom):
        self.base = base
        self.fathom = fathom

    def __call__(self, v, x):
        return self.base(self.fathom.native(v), x)

    def __getattr__(self, name):
        if name.startswith("__") or "base" not in self.__dict__:
            raise AttributeError(name)
        return getattr(self.__dict__["base"], name)


@dataclass
class EccTransitTarget:
    """Synthetic eccentric transit-fitting problem (anvil-ready)."""

    target: object
    transform: object
    loglike: object
    truth_model: np.ndarray       # (10,) true params, model units
    t_ref: float
    t_model: np.ndarray
    y: np.ndarray


def make_ecc_target(n_data: int = 100_000, baseline_days: float = 90.0,
                    yerr: float = 5e-4, seed: int = 11,
                    core: str = "metal", ecc: float = 0.3,
                    omega_deg: float = 63.0) -> EccTransitTarget:
    """Injection-recovery problem for the 10-parameter eccentric model."""
    engine, ChunkedGaussianLogLike = import_engine()
    rng = np.random.default_rng(seed)

    t_ref = 2_457_000.0
    t_abs = t_ref + np.sort(rng.uniform(0.0, baseline_days, size=n_data))
    t_model = t_abs - t_ref

    u1_true, u2_true = 0.40, 0.25
    q1_true, q2_true = u_to_q_np(u1_true, u2_true)
    w = math.radians(omega_deg)
    truth = np.array([
        1.2345, 3.456, 0.10, 0.30, 8.80,
        float(q1_true), float(q2_true),
        math.sqrt(ecc) * math.cos(w), math.sqrt(ecc) * math.sin(w), 1.0,
    ])
    t0_ref = float(truth[0]) - 0.009
    period_ref = float(truth[1]) + 0.0005
    truth_model = np.array([
        truth[0] - t0_ref, truth[1] - period_ref, truth[2], truth[3],
        truth[4], truth[5], truth[6], truth[7], truth[8], truth[9] - 1.0,
    ])
    x64 = epoch_center_times(t_model, t0_ref=t0_ref, period_ref=period_ref)
    model_fn = make_ecc_transit_flux(period_ref=period_ref, core=core)
    with mx.stream(mx.cpu):
        dev_true = np.array(
            model_fn(mx.array(truth_model[None, :], dtype=mx.float64),
                     mx.array(x64, dtype=mx.float64))[0], dtype=np.float64)
    y = 1.0 + dev_true + yerr * rng.standard_normal(n_data)
    y_fit = y - 1.0

    policy = engine.PrecisionPolicy()
    transform = engine.Transform([
        engine.ParamSpec("t0_off", lo=-0.5, hi=0.5,
                            report_offset=t_ref + t0_ref),
        engine.ParamSpec("p_off", lo=-0.05, hi=0.05,
                            report_offset=period_ref),
        engine.ParamSpec("r", lo=0.01, hi=0.5),
        engine.ParamSpec("b", lo=0.0, hi=1.2),
        engine.ParamSpec("a", lo=2.0, hi=50.0),
        engine.ParamSpec("q1", lo=0.0, hi=1.0),
        engine.ParamSpec("q2", lo=0.0, hi=1.0),
        # the (sqrt(e) cos w, sqrt(e) sin w) disc inscribed in its box;
        # e <= e_max(a, r) and |cos i| <= 1 are joint, so they are the
        # barrier's job, not the box's.
        engine.ParamSpec("secosw", lo=-0.95, hi=0.95),
        engine.ParamSpec("sesinw", lo=-0.95, hi=0.95),
        engine.ParamSpec("df0", lo=-0.01, hi=0.01, report_offset=1.0),
    ])
    loglike = PenalizedLogLike(
        ChunkedGaussianLogLike(model_fn, x64, y_fit,
                               np.full(n_data, yerr), policy),
        ecc_constraint_penalty)
    target = engine.TransformedLogDensity(
        loglike, transform, model_log_prob_hi=loglike.hi)
    return EccTransitTarget(
        target=target, transform=transform, loglike=loglike,
        truth_model=truth_model, t_ref=t_ref, t_model=t_model, y=y)
