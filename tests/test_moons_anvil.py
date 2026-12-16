"""make_transit_target with a moon: the parameter layout, the model against
TransitModel, exposures, the two precisions and gradients."""

import math

import mlx.core as mx
import numpy as np
import pytest

import elome
from elome.anvil import import_engine, make_transit_target, transit_param_names
from elome.ld import hybrid4_to_q_np, u_to_q_np

engine, _ = import_engine()
T0, PER, RP, A, INC = 2500.123456, 12.345, 0.08, 25.0, 89.4
MOON = dict(moon_r=0.35, moon_a=6.0, moon_per=0.9, moon_q=0.02, moon_inc=88.0,
            moon_node=10.0, moon_phase=40.0)
LAWS = {"quadratic": [0.4, 0.25], "hybrid4": [0.2, 0.25, 0.1, 0.05]}
EXP = 30.0 / 1440.0
BOUNDS = {"moon_p_off": (-0.05, 0.05)}


def _params(law, ecc=0.0, w=90.0, moon_ecc=0.0, moon_w=0.0):
    p = elome.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = T0, PER, RP, A, INC, ecc, w
    p.limb_dark, p.u = law, LAWS[law]
    for k, v in MOON.items():
        setattr(p, k, v)
    p.moon_ecc, p.moon_w = moon_ecc, moon_w
    return p


def _target(law="quadratic", ecc=0.0, w=90.0, moon_ecc=0.0, moon_w=0.0, n=300,
            yerr=2e-4, bounds=None, **kw):
    """Three transits through TransitModel, and the target built on them."""
    rng = np.random.default_rng(1)
    t = np.sort(np.concatenate([T0 + k * PER + rng.uniform(-0.45, 0.45, n)
                                for k in range(3)]))
    p = _params(law, ecc, w, moon_ecc, moon_w)
    mkw = {}
    if kw.get("exp_time"):
        rule = kw.get("integration", "contact")
        mkw = (dict(exp_time=kw["exp_time"], integration="contact", n_gl=kw.get("n_gl", 5))
               if rule == "contact" else
               dict(exp_time=kw["exp_time"], supersample_factor=kw.get("n_sub", 1)))
    flux = elome.TransitModel(p, t, **{"dtype": mx.float64, **mkw}).light_curve(p)
    tt = make_transit_target(t, flux + yerr * rng.standard_normal(t.size), yerr,
                             T0 + 0.003, PER - 0.0005, limb_dark=law, moon=True,
                             moon_period_guess=MOON["moon_per"] + 0.0002,
                             eccentric=ecc > 0.0, moon_eccentric=moon_ecc > 0.0,
                             bounds=BOUNDS if bounds is None else bounds, **kw)
    return tt, flux


def _truth(tt, ecc=0.0, w=90.0, moon_ecc=0.0, moon_w=0.0):
    b = A * math.cos(math.radians(INC))
    kw = dict(r=RP, a=A, b=b)
    if tt.eccentric:
        kw["b"] = b * (1.0 - ecc ** 2) / (1.0 + ecc * math.sin(math.radians(w)))
        kw["secosw"] = math.sqrt(ecc) * math.cos(math.radians(w))
        kw["sesinw"] = math.sqrt(ecc) * math.sin(math.radians(w))
    u = LAWS[tt.limb_dark]
    q = u_to_q_np(*u) if tt.limb_dark == "quadratic" else hybrid4_to_q_np(np.array(u))
    kw.update({f"q{j + 1}": float(v) for j, v in enumerate(q)})
    kw.update(moon_r=MOON["moon_r"], moon_a=MOON["moon_a"], moon_per=MOON["moon_per"],
              moon_q=MOON["moon_q"], cos_moon_inc=math.cos(math.radians(MOON["moon_inc"])),
              moon_node=MOON["moon_node"], moon_phase=MOON["moon_phase"])
    if "moon_secosw" in tt.param_names:
        kw["moon_secosw"] = math.sqrt(moon_ecc) * math.cos(math.radians(moon_w))
        kw["moon_sesinw"] = math.sqrt(moon_ecc) * math.sin(math.radians(moon_w))
    return tt.model_params(t0=T0, period=PER, **kw)


def _model(tt, v, dtype=mx.float64):
    if dtype == mx.float64:
        with mx.stream(mx.cpu):
            return np.array(tt.model_fn(mx.array(v[None], dtype=dtype),
                                        mx.array(tt.x64, dtype=dtype)))[0]
    return np.array(tt.model_fn(mx.array(v[None], dtype=dtype),
                                mx.array(tt.x64, dtype=dtype)), dtype=np.float64)[0]


class TestLayout:
    def test_names(self):
        names = transit_param_names("hybrid4", eccentric=True, moon=True,
                                    moon_eccentric=True)
        assert names[9:11] == ["secosw", "sesinw"]
        assert names[11:] == ["moon_r", "moon_a", "moon_p_off", "moon_q", "cos_moon_inc",
                              "moon_node", "moon_phase", "moon_secosw", "moon_sesinw",
                              "df0"]

    @pytest.mark.parametrize("kw,match", [
        (dict(moon_eccentric=True), "moon=True"),
        (dict(moon=True, n_spots=1, limb_dark="hybrid4"), "unspotted"),
        (dict(moon=True, transittype="both"), "primary"),
    ])
    def test_bad_layouts(self, kw, match):
        with pytest.raises(ValueError, match=match):
            transit_param_names(**kw)

    def test_target_checks(self):
        t = T0 + np.linspace(-0.3, 0.3, 50)
        y = np.ones_like(t)
        with pytest.raises(ValueError, match="moon_period_guess"):
            make_transit_target(t, y, 1e-4, T0, PER, moon=True, bounds=BOUNDS)
        with pytest.raises(ValueError, match="moon=True"):
            make_transit_target(t, y, 1e-4, T0, PER, moon_period_guess=1.0)
        with pytest.raises(ValueError, match="no default box"):
            make_transit_target(t, y, 1e-4, T0, PER, moon=True, moon_period_guess=1.0)


class TestModel:
    @pytest.mark.parametrize("law", ["quadratic", "hybrid4"])
    def test_model_is_transit_model(self, law):
        tt, flux = _target(law)
        assert not tt.compile_step and tt.x64.shape[0] == 3
        assert np.max(np.abs(_model(tt, _truth(tt)) - (flux - 1.0))) < 1e-12
        assert flux.min() < 1.0 - 5e-3

    def test_eccentric_planet_and_moon(self):
        orb = dict(ecc=0.2, w=63.0, moon_ecc=0.1, moon_w=200.0)
        tt, flux = _target("hybrid4", **orb)
        assert np.max(np.abs(_model(tt, _truth(tt, **orb)) - (flux - 1.0))) < 1e-12

    @pytest.mark.parametrize("kw", [dict(exp_time=EXP),
                                    dict(exp_time=EXP, integration="supersample", n_sub=5)])
    def test_exposures(self, kw):
        tt, flux = _target("quadratic", **kw)
        assert np.max(np.abs(_model(tt, _truth(tt)) - (flux - 1.0))) < 1e-12

    def test_model_params_and_report(self):
        tt, _ = _target()
        v = _truth(tt)
        assert v[tt.param_names.index("moon_p_off")] == pytest.approx(-0.0002, abs=1e-15)
        rep = tt.transform.to_physical(v[None])[0]
        assert rep[tt.param_names.index("moon_p_off")] == pytest.approx(MOON["moon_per"],
                                                                        abs=1e-14)

    @pytest.mark.parametrize("law,tol", [("quadratic", 5e-7), ("hybrid4", 1e-7)])
    def test_float32(self, law, tol):
        tt, _ = _target(law, exp_time=EXP)
        v = _truth(tt)
        assert np.max(np.abs(_model(tt, v, mx.float32) - _model(tt, v))) < tol

    def test_many_chains_at_once(self):
        tt, _ = _target("hybrid4", exp_time=EXP)
        v = _truth(tt)
        rng = np.random.default_rng(3)
        V = v[None] + 1e-3 * rng.standard_normal((4, v.size)) * (np.abs(v) + 0.1)
        with mx.stream(mx.cpu):
            F = np.array(tt.model_fn(mx.array(V, dtype=mx.float64),
                                     mx.array(tt.x64, dtype=mx.float64)))
        G = np.stack([_model(tt, x) for x in V])
        assert np.max(np.abs(F - G)) < 1e-15


@pytest.mark.parametrize("dtype", [mx.float64, mx.float32])
def test_log_prob_gradients_are_finite(dtype):
    tt, _ = _target("hybrid4", ecc=0.2, w=63.0, moon_ecc=0.1, moon_w=200.0, exp_time=EXP)
    u0 = tt.transform.from_model_np(_truth(tt, 0.2, 63.0, 0.1, 200.0))
    rng = np.random.default_rng(4)
    U = (u0[None] + 0.01 * rng.standard_normal((3, u0.size))).astype(
        np.float64 if dtype == mx.float64 else np.float32)
    ctx = mx.stream(mx.cpu) if dtype == mx.float64 else mx.stream(mx.default_stream(
        mx.default_device()))
    with ctx:
        lp, g = mx.value_and_grad(lambda u: mx.sum(tt.target.log_prob(u)))(
            mx.array(U, dtype=dtype))
        assert np.isfinite(float(lp)) and np.all(np.isfinite(np.array(g)))


@pytest.mark.parametrize("law", ["quadratic", "hybrid4"])
def test_finite_across_the_prior_box(law):
    """Draws from the whole box -- a moon inside the planet, edge-on orbits,
    eccentric moons -- give finite fluxes and gradients."""
    tt, _ = _target(law, ecc=0.2, w=63.0, moon_ecc=0.1, moon_w=200.0, exp_time=EXP)
    U = tt.transform.from_model_np(tt.transform.sample_prior_model(
        64, np.random.default_rng(5))).astype(np.float32)
    lp, g = mx.value_and_grad(lambda u: mx.sum(tt.target.log_prob(u)))(mx.array(U))
    assert np.isfinite(float(lp)) and np.all(np.isfinite(np.array(g)))


@pytest.mark.parametrize("law", ["quadratic", "hybrid4"])
@pytest.mark.parametrize("exp_time", [0.0, EXP], ids=["none", "contact"])
def test_moon_r_zero_at_the_box_edge(law, exp_time):
    """moon_r = 0, the box's edge (and below float32's range): finite
    gradients for every chain in either precision."""
    from elome.anvil import make_moon_transit_flux
    from elome.moons import moon_turns_ref
    from elome.orbit import epoch_center_times
    per, mper = 12.345, 0.9
    ep = epoch_center_times(np.linspace(-0.3, 0.3, 40), 0.0, per)
    x = np.vstack([ep[0], ep[1], moon_turns_ref(ep[1], per, mper)])
    fn = make_moon_transit_flux(per, mper, law, exp_time=exp_time)
    vals = dict(t0_off=0.0, p_off=0.0, r=0.08, b=0.2, a=25.0, moon_r=0.0, moon_a=6.0,
                moon_p_off=0.0, moon_q=0.02, cos_moon_inc=0.05, moon_node=10.0,
                moon_phase=0.0, df0=1.0)
    names = transit_param_names(law, moon=True)
    V = np.array([[vals.get(n, 0.3) for n in names]] * 2)
    V[1, names.index("moon_r")] = 1e-32
    for dt, st in ((mx.float64, mx.cpu), (mx.float32, mx.gpu)):
        with mx.stream(st):
            g = mx.grad(lambda th: mx.sum(fn(th, mx.array(x, dtype=dt))))(mx.array(V, dtype=dt))
        assert np.all(np.isfinite(np.array(g))), dt


def test_float32_far_from_the_reference_periods():
    """1000 orbits from t0 with the moon's period up to 0.2 d off its
    reference (a sampler's aliases): k d_ratio, hundreds of turns, in
    float-float arithmetic keeps float32 at its photometry's level (it was
    up to 8.7e-6 off)."""
    from elome.anvil import make_moon_transit_flux
    from elome.moons import moon_turns_ref
    from elome.orbit import epoch_center_times
    per, mper = 12.345, 0.9
    t = np.concatenate([k * per + np.linspace(-0.25, 0.25, 60) for k in (0, 10, 400, 1000)])
    ep = epoch_center_times(t, 0.0, per)
    x = np.vstack([ep[0], ep[1], moon_turns_ref(ep[1], per, mper)])
    names = transit_param_names("hybrid4", moon=True)
    fn = make_moon_transit_flux(per, mper, "hybrid4")
    vals = dict(t0_off=0.0, r=0.08, b=0.2, a=25.0, moon_r=0.4, moon_a=6.0, moon_q=0.02,
                cos_moon_inc=0.05, moon_node=10.0, moon_phase=40.0, df0=1.0)
    V = []
    for moff in (0.0, 0.01, 0.05, 0.2):
        for poff in (0.0, 1e-3):
            V.append([{**vals, "moon_p_off": moff, "p_off": poff}.get(n, 0.3) for n in names])
    V = np.array(V, dtype=np.float32).astype(np.float64)      # the same values in both
    with mx.stream(mx.cpu):
        f64 = np.array(fn(mx.array(V, dtype=mx.float64), mx.array(x, dtype=mx.float64)))
    f32 = np.array(fn(mx.array(V, dtype=mx.float32), mx.array(x, dtype=mx.float32)))
    assert np.abs(f32 - f64).max() < 1e-7                      # measured 4.2e-8


def test_reference_periods_are_checked():
    from elome.anvil import make_moon_transit_flux
    for per, mper in ((10.0, 0.0), (10.0, -1.0), (10.0, np.nan), (0.0, 1.0)):
        with pytest.raises(ValueError, match="finite and > 0"):
            make_moon_transit_flux(per, mper)


@pytest.mark.slow
def test_chees_smoke_with_a_moon():
    """A short ChEES-HMC run, uncompiled as the target asks: no divergences,
    every parameter within 4 sd of the truth it started at."""
    tt, _ = _target("quadratic")
    v = _truth(tt)
    u0 = tt.transform.from_model_np(v)
    rng = np.random.default_rng(2)
    u = mx.array((u0 + 0.002 * rng.standard_normal((32, u0.size))).astype(np.float32))
    res = engine.run(engine.ChEESHMC(tt.target, max_leapfrog=32), tt.target, u,
                     n_warmup=60, n_samples=40, seed=1, compile_step=tt.compile_step)
    assert res.extras.get("n_divergent", 0) == 0
    draws = tt.transform.model_np(res.get_chain(flat=True).astype(np.float64))
    assert (np.abs(draws.mean(0) - v) < 4.0 * (draws.std(0) + 1e-12)).all()


# ---------------------------------------------------------------------------
# the moon's period in vernier coordinates (Hippke & Heller 2026)
# ---------------------------------------------------------------------------

def _vtarget(law="quadratic", **kw):
    from elome.anvil import vernier_moon_period
    nb = vernier_moon_period(PER - 0.0005, MOON["moon_per"] + 0.0002, 0.7, 1.2)
    return _target(law, moon_period_coords="vernier", bounds={"moon_orbits": nb}, **kw)


def test_vernier_names_box_and_no_gradients():
    tt, _ = _vtarget()
    i = tt.param_names.index("moon_advance")
    assert tt.param_names[i + 1] == "moon_orbits" and "moon_p_off" not in tt.param_names
    assert tt.param_names == transit_param_names(moon=True, moon_period_coords="vernier")
    lo, hi = tt.moon_period_box
    assert lo <= 0.7 and hi >= 1.2
    # whole plateaus: at most one alias spacing (P_m^2 / P) beyond the range
    assert 0.7 - lo < 0.7 ** 2 / PER * 1.1 and hi - 1.2 < 1.2 ** 2 / PER * 1.1
    assert tt.target.supports_grad is False
    with pytest.raises(ValueError, match="gradient"):
        engine.ChEESHMC(tt.target)


def test_vernier_matches_the_offset_target_in_float64():
    """Same physical point, same likelihood: the two targets differ by the
    prior weight log P - 2 log(P / P_m) alone."""
    tv, _ = _vtarget()
    lo, hi = tv.moon_period_box
    to, _ = _target(bounds={"moon_p_off": (lo - tv.moon_period_ref, hi - tv.moon_period_ref)})
    v0 = _truth(to)
    rng = np.random.default_rng(4)
    worst = 0.0
    for mp in rng.uniform(lo, hi, 12):
        kw = {n: v0[to.param_names.index(n)] for n in to.param_names
              if n not in ("t0_off", "p_off", "moon_p_off", "df0")}
        per = PER + 1e-4
        vv = tv.model_params(T0, per, moon_per=mp, **kw)
        vo = to.model_params(T0, per, moon_per=mp, **kw)
        assert abs(tv.moon_periods(vv) - mp) < 1e-12
        with mx.stream(mx.cpu):
            lv = float(tv.loglike.hi(mx.array(vv[None], dtype=mx.float64))[0])
            lo_ = float(to.loglike.hi(mx.array(vo[None], dtype=mx.float64))[0])
        w = math.log(per) - 2.0 * math.log(per / mp)
        worst = max(worst, abs(lv - lo_ - w))
    assert worst < 1e-6


def test_vernier_weight_is_the_period_jacobian():
    """log_weight = log |dP_m / d moon_advance| at fixed moon_orbits, so the
    prior is uniform in the moon's period."""
    from elome.anvil import VernierMoonPeriod
    vm = VernierMoonPeriod(30.0, 0.9, 25, 50)
    rng = np.random.default_rng(2)
    p_off = rng.uniform(-1e-3, 1e-3, 50)
    adv = rng.uniform(0.01, 0.99, 50)
    orb = rng.uniform(25, 51, 50)
    h = 1e-7
    d = (vm.moon_period(p_off, adv + h, orb) - vm.moon_period(p_off, adv - h, orb)) / (2 * h)
    with mx.stream(mx.cpu):
        lw = np.array(vm.log_weight(*(mx.array(z, dtype=mx.float64) for z in (p_off, adv, orb))))
    assert np.abs(np.log(np.abs(d)) - lw).max() < 1e-6


def test_vernier_round_trip_and_seam():
    """The guessed period sits at moon_advance 1/2, so the seam of r lies
    opposite it; moon_orbits comes back at the middle of its plateau."""
    tt, _ = _vtarget()
    v0 = _truth(tt)
    kw = {n: v0[tt.param_names.index(n)] for n in tt.param_names
          if n not in ("t0_off", "p_off", "moon_advance", "moon_orbits", "df0")}
    vg = tt.model_params(T0, tt.period_ref, moon_per=tt.moon_period_ref, **kw)
    assert abs(vg[tt.param_names.index("moon_advance")] - 0.5) < 1e-9
    for mp in (0.75, 0.9, 1.1):
        v = tt.model_params(T0, PER, moon_per=mp, **kw)
        o = v[tt.param_names.index("moon_orbits")]
        assert o % 1.0 == 0.5 and 0.0 <= v[tt.param_names.index("moon_advance")] < 1.0
        assert abs(tt.moon_periods(v) - mp) < 1e-12
    with pytest.raises(ValueError, match="outside"):
        tt.model_params(T0, PER, moon_per=2.0, **kw)


def test_vernier_box_top_is_the_last_plateau():
    """A sampler at the box's top edge (moon_orbits = n_hi + 1 after
    float32 saturation) stays on the last plateau."""
    tt, _ = _vtarget()
    vm = tt.moon_vernier
    v = _truth(tt)
    io = tt.param_names.index("moon_orbits")
    a, b = v.copy(), v.copy()
    a[io], b[io] = vm.n_hi + 1.0, vm.n_hi + 0.5
    assert tt.moon_periods(a) == tt.moon_periods(b)
    fa, fb = _model(tt, a), _model(tt, b)
    assert np.array_equal(fa, fb)


def test_vernier_bounds_are_checked():
    with pytest.raises(ValueError, match="moon_orbits"):
        _target(moon_period_coords="vernier", bounds={})
    for bad in ((25.5, 50), (0, 50), (30, 20)):
        with pytest.raises(ValueError, match="whole numbers"):
            _target(moon_period_coords="vernier", bounds={"moon_orbits": bad})
    with pytest.raises(ValueError, match="unknown parameter"):
        _target(moon_period_coords="vernier", bounds={"moon_orbits": (10, 20),
                                                     "moon_p_off": (-0.1, 0.1)})
    with pytest.raises(ValueError, match="moon_advance's box is fixed"):
        _target(moon_period_coords="vernier", bounds={"moon_orbits": (10, 20),
                                                     "moon_advance": (0.2, 0.8)})
    with pytest.raises(ValueError, match="moon_period_coords"):
        transit_param_names(moon_period_coords="vernier")
    with pytest.raises(ValueError, match="moon_period_coords"):
        transit_param_names(moon=True, moon_period_coords="ratio")
    from elome.anvil import vernier_moon_period
    with pytest.raises(ValueError, match="planet's"):
        vernier_moon_period(PER, 0.9, 0.5, 2 * PER)


@pytest.mark.slow
def test_vernier_ensemble_crosses_aliases():
    """A short ensemble run from one plateau reaches its neighbours: the
    aliases are steps of a nat or so, not 100-nat walls."""
    from anvil.kernels.ensemble import DEMove, EnsembleKernel, StretchMove
    tt, _ = _vtarget()
    v = _truth(tt)
    u0 = tt.transform.from_model_np(v)
    rng = np.random.default_rng(3)
    u = mx.array((u0 + 0.01 * rng.standard_normal((64, u0.size))).astype(np.float32))
    res = engine.run(EnsembleKernel(tt.target, moves=[(StretchMove(), 0.5), (DEMove(), 0.5)]),
                     tt.target, u, n_warmup=100, n_samples=200, seed=1,
                     compile_step=tt.compile_step)
    draws = tt.transform.model_np(res.get_chain(flat=True).astype(np.float64))
    n = np.floor(draws[:, tt.param_names.index("moon_orbits")])
    assert len(np.unique(n)) >= 3
    assert np.all(np.isfinite(res.get_log_prob()))
