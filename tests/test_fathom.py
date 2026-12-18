"""Fathom coordinates (elome.fathom) and make_transit_target(coords="fathom").

The map must be a bijection on transiting geometries, its log-Jacobian
must be the true one (finite differences, and an integral over a box), the
float32 MLX map must track the float64 one, and the target must be the
native likelihood plus that Jacobian, so the prior stays exact.
"""

import math
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

import elome
from elome.anvil import import_engine, make_transit_target
from elome.fathom import (a_from_log_rho, fathom_to_physical,
                          log_rho_from_a, physical_to_fathom)
from elome.ld import u_to_q_np

LAWS = (("quadratic", 2), ("hybrid2", 2), ("hybrid4", 4), ("hybrid5", 5))
PER = 5.0


def _geometries(n, seed, nq, grazing_only=False):
    """Random transiting (r, b, a, q), grazing ones included."""
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(math.log(0.005), math.log(0.9), n))
    lo = np.maximum(1.0 - r, 0.0) if grazing_only else 0.01
    b = rng.uniform(lo, 0.999 * (1.0 + r))
    a = (1.0 + r) * np.exp(rng.uniform(0.05, 4.0, n))
    q = rng.uniform(0.02, 0.98, (n, nq))
    return r, b, a, q


@pytest.mark.parametrize("law,nq", LAWS)
def test_round_trip(law, nq):
    r, b, a, q = _geometries(4000, 1, nq)
    e = physical_to_fathom(r, b, PER, q, a=a, limb_dark=law)
    rr, bb, aa, lr, lj = fathom_to_physical(*e, PER, q, limb_dark=law)
    assert np.all(np.isfinite(lj))
    np.testing.assert_allclose(rr, r, rtol=1e-11)
    np.testing.assert_allclose(bb, b, rtol=1e-11)
    np.testing.assert_allclose(aa, a, rtol=1e-11)
    np.testing.assert_allclose(lr, log_rho_from_a(a, PER), atol=1e-11)


@pytest.mark.parametrize("law,nq", LAWS)
def test_log_jac_matches_finite_differences(law, nq):
    r, b, a, q = _geometries(1500, 2, nq)
    # away from internal tangency (g = 1), where the map is only C1
    g = (1 + r - b) * (1 + r + b) / (4 * r)
    keep = np.abs(g - 1.0) > 1e-3
    r, b, a, q = r[keep], b[keep], a[keep], q[keep]
    E = np.stack(physical_to_fathom(r, b, PER, q, a=a, limb_dark=law), axis=1)
    lj = fathom_to_physical(*E.T, PER, q, limb_dark=law)[4]
    h = 1e-6
    J = np.empty((len(r), 3, 3))
    for j in range(3):
        Ep, Em = E.copy(), E.copy()
        Ep[:, j] += h
        Em[:, j] -= h
        tp = fathom_to_physical(*Ep.T, PER, q, limb_dark=law)
        tm = fathom_to_physical(*Em.T, PER, q, limb_dark=law)
        for i, k in enumerate((0, 1, 3)):            # r, b, ln rho*
            J[:, i, j] = (tp[k] - tm[k]) / (2 * h)
    fd = np.log(np.abs(np.linalg.det(J)))
    assert np.max(np.abs(fd - lj)) < 5e-5
    assert np.median(np.abs(fd - lj)) < 1e-7


@pytest.mark.parametrize("box", [((0.09, 0.11), (0.2, 0.4), (7.0, 7.5)),
                                 ((0.09, 0.11), (0.95, 1.05), (7.0, 7.5))],
                         ids=["central", "grazing"])
def test_jacobian_integrates_to_the_box_volume(box):
    """int 1_B(theta(eta)) |J| d eta = vol(B): the prior is exact as a
    measure, grazing chords included."""
    (r0, r1), (b0, b1), (l0, l1) = box
    q = np.array([0.36, 0.3])
    grid = np.array(np.meshgrid(np.linspace(r0, r1, 9), np.linspace(b0, b1, 9),
                                np.linspace(l0, l1, 9))).reshape(3, -1)
    E = np.stack(physical_to_fathom(grid[0], grid[1], PER, q, log_rho=grid[2]), 1)
    lo, hi = E.min(0), E.max(0)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    rng = np.random.default_rng(5)
    n = 400_000
    eta = lo + (hi - lo) * rng.uniform(size=(n, 3))
    r, b, _, lr, lj = fathom_to_physical(*eta.T, PER, q)
    inside = ((r >= r0) & (r <= r1) & (b >= b0) & (b <= b1) & (lr >= l0)
              & (lr <= l1) & np.isfinite(lj))
    vol = np.prod(hi - lo) * np.mean(np.where(inside, np.exp(lj), 0.0))
    assert vol == pytest.approx((r1 - r0) * (b1 - b0) * (l1 - l0), rel=0.02)


@pytest.mark.parametrize("law,nq", LAWS)
def test_mlx_float64_is_the_numpy_map(law, nq):
    r, b, a, q = _geometries(2000, 3, nq)
    e = physical_to_fathom(r, b, PER, q, a=a, limb_dark=law)
    ref = fathom_to_physical(*e, PER, q, limb_dark=law)
    with mx.stream(mx.cpu):
        out = fathom_to_physical(*(mx.array(x, dtype=mx.float64) for x in e),
                                 PER, mx.array(q, dtype=mx.float64), limb_dark=law)
        assert all(x.dtype == mx.float64 for x in out)
        out = [np.array(x) for x in out]
    for o, x in zip(out, ref):
        np.testing.assert_allclose(o, x, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("law,nq", LAWS)
def test_mlx_float32_tracks_float64(law, nq):
    r, b, a, q = _geometries(4000, 4, nq)
    e = physical_to_fathom(r, b, PER, q, a=a, limb_dark=law)
    ref = fathom_to_physical(*e, PER, q, limb_dark=law)
    out = fathom_to_physical(*(mx.array(x.astype(np.float32)) for x in e), PER,
                             mx.array(q.astype(np.float32)), limb_dark=law)
    assert out[0].dtype == mx.float32
    out = [np.array(x, np.float64) for x in out]
    assert np.all(np.isfinite(out[4]))
    for k, rel in ((0, True), (1, True), (3, False), (4, False)):
        d = np.abs(out[k] - ref[k]) / (np.abs(ref[k]) if rel else 1.0)
        assert np.median(d) < 1e-6 and np.max(d) < 2e-4


def test_mlx_map_is_differentiable():
    q = mx.array([[0.36, 0.3]])

    def f(x):
        out = fathom_to_physical(x[:, 0], x[:, 1], x[:, 2], PER, q)
        return mx.sum(out[0] + out[1] + out[3] + out[4])

    e = physical_to_fathom(0.1, 0.5, PER, np.array([0.36, 0.3]), a=12.0)
    g = mx.grad(f)(mx.array([list(e)], dtype=mx.float32))
    assert np.all(np.isfinite(np.array(g)))


def test_no_geometry_is_minus_inf():
    # T14 beyond P/2, and a depth no r < 1 reaches at a grazing chord
    q = np.array([0.36, 0.3])
    assert fathom_to_physical(-5.0, 0.0, math.log(0.6 * PER), PER, q)[4] == -np.inf
    assert fathom_to_physical(0.0, 8.0, math.log(0.1), PER, q)[4] == -np.inf


def test_depth_beyond_r_1_is_minus_inf():
    # a central chord with depth 2: the solution has r > 1, which is no
    # occulted area; both maps reject it
    q = np.array([0.4, 0.3])
    args = (math.log(2.0), -1.0, math.log(0.1), 3.5)
    assert fathom_to_physical(*args, q)[4] == -np.inf
    with mx.stream(mx.cpu):
        lj = fathom_to_physical(mx.array(args[0], dtype=mx.float64), *args[1:],
                                q)[4]
        assert float(lj) == -np.inf
    # just below r = 1 stays finite
    ld, z, lt = physical_to_fathom(0.95, 0.2, 3.5, q, a=10.0)
    assert np.isfinite(fathom_to_physical(ld, z, lt, 3.5, q)[4])


def test_mlx_overflow_is_minus_inf_not_nan():
    # zeta = -100 overflows exp(-zeta) in float32: a rejection, never NaN
    q = np.array([0.4, 0.3])
    lj = fathom_to_physical(mx.array(-4.6), -100.0, -2.3, 3.5, q)[4]
    assert float(lj) == -np.inf


@pytest.mark.parametrize("kw,match", [
    (dict(r=0.1, b=0.0, a=10.0), "0 < b"),
    (dict(r=0.1, b=1.1, a=10.0), "0 < b"),
    (dict(r=1.2, b=0.3, a=10.0), "0 < r < 1"),
    (dict(r=0.1, b=0.3, a=1.05), "a > 1"),
    (dict(r=0.1, b=0.3), "not both"),
    (dict(r=0.1, b=0.3, a=10.0, log_rho=7.0), "not both"),
])
def test_physical_to_fathom_refuses(kw, match):
    with pytest.raises(ValueError, match=match):
        physical_to_fathom(period=PER, q=np.array([0.3, 0.3]), **kw)


def test_density_helpers():
    a = np.array([3.0, 10.0, 200.0])
    np.testing.assert_allclose(a_from_log_rho(log_rho_from_a(a, 7.3), 7.3), a,
                               rtol=1e-14)
    # the Sun seen by a 1 AU, 1 yr orbit: a = 215.03 R_sun, rho = 1408 kg m^-3
    assert math.exp(log_rho_from_a(215.032, 365.25636)) == pytest.approx(1408, rel=2e-3)


def test_wrong_number_of_q():
    with pytest.raises(ValueError, match="takes 4"):
        fathom_to_physical(-5.0, 0.0, -2.0, PER, np.array([0.3, 0.3]),
                           limb_dark="hybrid4")


# ---------------------------------------------------------------------------
# make_transit_target(coords="fathom")
# ---------------------------------------------------------------------------

T0 = 2.1


def _data(law, n_days=15.0, yerr=1e-3, seed=3):
    t = np.arange(0.0, n_days, 2.0 / 1440.0)
    rng = np.random.default_rng(seed)
    q = list(u_to_q_np(0.4, 0.25)) if law == "quadratic" else [0.5, 0.4]
    tt = make_transit_target(t, np.ones_like(t), yerr, T0, PER, limb_dark=law)
    v = tt.model_params(t0=T0, period=PER, r=0.1, b=0.5, a=12.0, q1=q[0], q2=q[1])
    flux = 1.0 + np.array(tt.model_fn(mx.array(v[None].astype(np.float32)),
                                      mx.array(tt.x64.astype(np.float32))))[0]
    return t, flux + yerr * rng.standard_normal(t.size), yerr, q


@pytest.mark.parametrize("law", ["quadratic", "hybrid2"])
def test_target_is_native_likelihood_plus_jacobian(law):
    t, y, yerr, q = _data(law)
    nt = make_transit_target(t, y, yerr, T0, PER, limb_dark=law)
    ft = make_transit_target(t, y, yerr, T0, PER, limb_dark=law, coords="fathom")
    assert ft.param_names == ["t0_off", "p_off", "log_depth", "zeta", "log_t14",
                              "q1", "q2", "df0"]
    geo = [dict(t0=T0 + 1e-3 * i, period=PER + 1e-4 * i, r=0.1 + 0.002 * i,
                b=0.3 + 0.2 * i, a=12.0 - 0.3 * i, q1=q[0], q2=q[1])
           for i in range(5)]                         # the last one grazes
    vn = np.array([nt.model_params(**k) for k in geo])
    vf = np.array([ft.model_params(**k) for k in geo])
    phys = ft.physical(vf)
    for k in ("r", "b", "a"):
        np.testing.assert_allclose(phys[k], [g[k] for g in geo], rtol=1e-11)
    np.testing.assert_allclose(phys["t0"], [g["t0"] for g in geo], rtol=0, atol=1e-9)
    lj = fathom_to_physical(vf[:, 2], vf[:, 3], vf[:, 4], phys["period"],
                            vf[:, 5:7], limb_dark=law)[4]
    with mx.stream(mx.cpu):
        hn = np.array(nt.loglike.hi(mx.array(vn, dtype=mx.float64)))
        hf = np.array(ft.loglike.hi(mx.array(vf, dtype=mx.float64)))
    np.testing.assert_allclose(hf, hn + lj, rtol=0, atol=1e-8)
    # float32: the native target's own float32 noise sets the scale
    ln = np.array(nt.loglike(mx.array(vn.astype(np.float32))))
    lf = np.array(ft.loglike(mx.array(vf.astype(np.float32))))
    assert np.max(np.abs(lf - (hf))) < 10 * max(np.max(np.abs(ln - hn)), 1e-3)


def test_target_physical_boxes_and_priors():
    import anvil
    t, y, yerr, q = _data("quadratic")
    box = (math.log(500.0), math.log(3000.0))
    prior = anvil.Gaussian(math.log(1410.0), 0.3)
    ft = make_transit_target(t, y, yerr, T0, PER, coords="fathom",
                             bounds={"log_rho": box, "r": (0.02, 0.3)},
                             priors={"log_rho": prior})
    assert ft.log_rho_box == box
    good = dict(t0=T0, period=PER, q1=q[0], q2=q[1], r=0.1, b=0.5)
    a_in = float(a_from_log_rho(math.log(1410.0), PER))
    a_out = float(a_from_log_rho(math.log(4000.0), PER))
    v = np.array([ft.model_params(a=a_in, **good), ft.model_params(a=a_out, **good),
                  ft.model_params(a=a_in, **{**good, "r": 0.35})])
    with mx.stream(mx.cpu):
        out = np.array(ft.loglike.hi(mx.array(v, dtype=mx.float64)))
    assert np.isfinite(out[0]) and out[1] == -np.inf and out[2] == -np.inf
    # the Gaussian's in-graph term is added at the mapped ln rho*
    plain = make_transit_target(t, y, yerr, T0, PER, coords="fathom",
                                bounds={"log_rho": box, "r": (0.02, 0.3)})
    with mx.stream(mx.cpu):
        base = np.array(plain.loglike.hi(mx.array(v[:1], dtype=mx.float64)))
    bound = prior.bind(*box, "log_rho")
    assert out[0] - base[0] == pytest.approx(
        float(np.asarray(bound.log_pdf_np(np.array([math.log(1410.0)])))[0]), abs=1e-9)


def test_target_model_and_density_take_sampled_vectors():
    import anvil
    t, y, yerr, q = _data("hybrid2")
    nt = make_transit_target(t, y, yerr, T0, PER, limb_dark="hybrid2")
    prior = anvil.Gaussian(0.4, 0.2)
    ft = make_transit_target(t, y, yerr, T0, PER, limb_dark="hybrid2",
                             coords="fathom", priors={"b": prior})
    geo = [dict(t0=T0, period=PER, r=0.1, b=b, a=12.0, q1=q[0], q2=q[1])
           for b in (0.2, 0.5, 0.95)]
    vn = np.array([nt.model_params(**k) for k in geo])
    vf = np.array([ft.model_params(**k) for k in geo])
    with mx.stream(mx.cpu):
        x = mx.array(ft.x64, dtype=mx.float64)
        mn = np.array(nt.model_fn(mx.array(vn, dtype=mx.float64), x))
        mf = np.array(ft.model_fn(mx.array(vf, dtype=mx.float64), x))
        np.testing.assert_allclose(mf, mn, rtol=0, atol=1e-12)
        # the whole target is the native likelihood plus coords_log_density
        cd = np.array(ft.coords_log_density(mx.array(vf, dtype=mx.float64)))
        hn = np.array(nt.loglike.hi(mx.array(vn, dtype=mx.float64)))
        hf = np.array(ft.loglike.hi(mx.array(vf, dtype=mx.float64)))
        np.testing.assert_allclose(hf, hn + cd, rtol=0, atol=1e-8)
        assert np.all(np.array(nt.coords_log_density(
            mx.array(vn, dtype=mx.float64))) == 0.0)
        # outside the r box: -inf, and the model stays finite
        bad = vf.copy()
        bad[:, 2] = np.log(0.5)
        assert np.all(np.array(ft.coords_log_density(
            mx.array(bad, dtype=mx.float64))) == -np.inf)
        assert np.all(np.isfinite(np.array(ft.model_fn(
            mx.array(bad, dtype=mx.float64), x))))
    # the priors applied in the likelihood are recorded on the target
    assert set(ft.fathom_priors) == {"b"} and nt.fathom_priors is None
    assert ft.fathom_priors["b"] is ft.loglike.priors["b"]


def test_fathom_loglike_is_exported():
    import elome.anvil as ea
    assert "FathomLogLike" in ea.__all__


def test_native_target_takes_priors():
    import anvil
    t, y, yerr, _ = _data("quadratic", n_days=6.0)
    tt = make_transit_target(t, y, yerr, T0, PER, priors={"a": anvil.LogUniform()})
    assert isinstance(tt.transform.priors[tt.param_names.index("a")], anvil.LogUniform)
    phys = tt.physical(tt.model_params(t0=T0, period=PER, r=0.1, b=0.3, a=12.0,
                                       q1=0.4, q2=0.3))
    assert phys["log_rho"] == pytest.approx(log_rho_from_a(12.0, PER), abs=1e-12)


@pytest.mark.parametrize("kw,match", [
    (dict(eccentric=True), "circular primary transit"),
    (dict(limb_dark="hybrid2", n_spots=1), "circular primary transit"),
    (dict(transittype="both"), "circular primary transit"),
    (dict(bounds={"r": (0.01, 1.5)}), "r < 1"),
    (dict(bounds={"zeta": (-3.0, 3.0)}), "no box of their own"),
    (dict(bounds={"a": (2.0, 50.0), "log_rho": (5.0, 9.0)}), "not both"),
    (dict(priors={"a": None}), "log_rho"),
    (dict(priors={"log_depth": None}), "priors on"),
])
def test_fathom_target_refuses(kw, match):
    t = np.linspace(0.0, 6.0, 500)
    with pytest.raises(ValueError, match=match):
        make_transit_target(t, np.ones_like(t), 1e-3, T0, PER, coords="fathom", **kw)


def test_native_target_refuses_fathom_options():
    t = np.linspace(0.0, 6.0, 500)
    with pytest.raises(ValueError, match="coords='fathom'"):
        make_transit_target(t, np.ones_like(t), 1e-3, T0, PER,
                            bounds={"log_rho": (5.0, 9.0)})
    with pytest.raises(ValueError, match="coords must be"):
        make_transit_target(t, np.ones_like(t), 1e-3, T0, PER, coords="shape")


def test_fathom_is_imported_lazily():
    code = ("import sys, elome, elome.anvil\n"
            "assert 'elome.fathom' not in sys.modules\n"
            "f = elome.fathom_to_physical\n"
            "assert 'elome.fathom' in sys.modules\n"
            "print('OK')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0 and out.stdout.strip() == "OK", out.stderr[-2000:]
