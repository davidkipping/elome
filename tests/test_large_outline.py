"""Oblate and tidally locked planets beyond the two-crossing domain: an
outline larger than the star (a white-dwarf host), or one long enough to
cross the stellar limb four times.

The columns against the independent polar-ray quadrature of
tests/oblate_oracle.py; the general form against the two-crossing one where
both apply; light curves, exposures and secondary eclipses against the
oracle on an independent numpy orbit (for a locked planet, test_tidal's
port of ellc's outline); the kinks against a dense scan; gradients against
finite differences; how the form is chosen; the frontend, fp64 and fp32.
"""

import copy
import math

import numpy as np
import mlx.core as mx
import pytest

import elome as el
from elome import oblate as OB
from elome import oblate_tau as OT
from elome.hybrid import large_occultors

import oblate_oracle as OR
from test_tidal import kh as tidal_kh, reference_flux as tidal_reference

W = {"hybrid2": [0.3, 0.2], "hybrid4": [0.2, 0.2, 0.1, 0.1],
     "hybrid5": [0.2, 0.2, 0.1, 0.1, 0.1]}
P, A_RS = 1.4, 5.0
TAU = np.linspace(-0.25, 0.25, 201)
EXP = 900.0 / 86400.0

# (x0, y0, A, B) in the principal frame: four crossings, a thin ellipse
# across the star, large partial overlaps, the star wholly covered, a
# mid-sized outline just beyond the two-crossing domain
CONFIGS = [
    (0.0, 0.0, 3.0, 0.5), (0.3, 0.2, 3.0, 0.5), (0.1, 0.9, 2.0, 0.3),
    (2.5, 0.3, 3.0, 2.0), (3.6, 1.0, 3.0, 2.0), (0.4, 1.2, 3.0, 2.0),
    (5.2, 0.4, 5.6, 4.6), (6.0, -0.9, 5.6, 4.6), (0.0, 0.0, 6.0, 5.0),
    (1.0, 0.0, 1.2, 1.1), (0.95, 0.1, 1.05, 0.95), (0.0, 0.0, 1.5, 0.8),
    (0.6, -0.5, 0.9, 0.45),
]


def F64(v):
    return mx.array(np.asarray(v, dtype=np.float64), dtype=mx.float64)


def rf(A, B):
    return math.sqrt(A * B), 1.0 - B / A


def gen_large(x0, y0, A, B, dt=mx.float64):
    r, f = rf(A, B)
    with mx.stream(mx.cpu if dt == mx.float64 else mx.gpu):
        g = OB._generator_cols_large(*(mx.array([v], dtype=dt) for v in (x0, y0, r, f)),
                                     "hybrid5")
        return np.array([float(v[0]) for v in g])


def eps5():
    return el.hybrid.get_law("hybrid5").eps


# ---------------------------------------------------------------------------
# the columns
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", CONFIGS)
def test_columns_match_the_oracle(cfg):
    ref = OR.columns(*cfg, eps5())[0]
    scale = np.maximum(1.0, np.abs(ref))           # hybrid5's inner pole: ~1e3
    assert (np.abs(gen_large(*cfg) - ref) / scale).max() < 1e-13
    assert (np.abs(gen_large(*cfg, mx.float32) - ref) / scale).max() < 1e-5


def test_the_general_form_is_the_two_crossing_form_inside_its_domain():
    rng = np.random.default_rng(4)
    worst = 0.0
    for _ in range(40):
        r = rng.uniform(0.01, 0.4)
        f = rng.uniform(1e-4, 0.6)
        if r > OB.max_r_eff(f):
            continue
        d = rng.uniform(0.0, 1.0 + 1.2 * r / math.sqrt(1 - f))
        ang = rng.uniform(0, 2 * math.pi)
        A, B = OB.axes(r, f)
        x0, y0 = d * math.cos(ang), d * math.sin(ang)
        with mx.stream(mx.cpu):
            two = OB.generator_cols_oblate(*(F64([v]) for v in (x0, y0, r, f)), "hybrid5")
            two = np.array([float(v[0]) for v in two])
        worst = max(worst, (np.abs(gen_large(x0, y0, A, B) - two)
                            / np.maximum(1.0, np.abs(two))).max())
    assert worst < 1e-13


def test_flux_matches_the_oracle_in_every_law():
    for law, w in W.items():
        for cfg in CONFIGS[::3]:
            r, f = rf(*cfg[2:])
            with mx.stream(mx.cpu):
                got = float(OB.flux_dev_oblate(F64([cfg[0]]), cfg[1], r, f, w, law)[0])
            assert abs(got - OR.law_flux_dev(law, w, *cfg)) < 1e-13, (law, cfg)


def test_a_round_outline_is_the_large_sphere():
    """f = 0 takes the spherical path's large-occultor form, and the
    ellipse at a tiny f is within O(f) of it."""
    for x0, y0, r in [(0.5, 0.2, 2.0), (2.6, 0.0, 2.0), (0.0, 0.0, 3.0)]:
        with mx.stream(mx.cpu):
            sph = el.hybrid.shape_cols(F64([math.hypot(x0, y0)]), r, "hybrid5")[0]
            at0 = OB.shape_cols_oblate(F64([x0]), y0, r, 0.0, "hybrid5")[0]
            tiny = OB.shape_cols_oblate(F64([x0]), y0, r, 1e-8, "hybrid5")[0]
        assert np.abs(np.array(at0) - np.array(sph)).max() < 1e-14
        assert np.abs(np.array(tiny) - np.array(sph)).max() < 1e-7


@pytest.mark.parametrize("cfg", [(0.3, 0.2, 3.0, 0.5), (3.6, 1.0, 3.0, 2.0),
                                 (0.1, 0.9, 2.0, 0.3), (0.6, -0.5, 0.9, 0.45)])
def test_gradients_match_finite_differences(cfg):
    x0, y0, A, B = cfg
    r, f = rf(A, B)
    w = W["hybrid5"]

    def L(v):
        return mx.sum(OB.flux_dev_oblate(v[0:1], v[1], v[2], v[3], w, "hybrid5",
                                         large_occultor=True))
    with mx.stream(mx.cpu):
        v = F64([x0, y0, r, f])
        g = np.array(mx.grad(L)(v))
        for i in range(4):
            e = np.zeros(4)
            e[i] = 1e-6
            fd = (float(L(v + F64(e))) - float(L(v - F64(e)))) / 2e-6
            assert abs(g[i] - fd) < 1e-7 * max(1.0, abs(fd)), (i, g[i], fd)


# ---------------------------------------------------------------------------
# choosing the form
# ---------------------------------------------------------------------------

def test_host_values_choose_the_form():
    assert not OB._large_outline(0.5, 0.3)          # 0.7^1.5 = 0.586
    assert OB._large_outline(0.6, 0.5)
    assert OB._large_outline(2.0, 0.0)
    assert OB._large_outline(np.array([0.1, 1.5]), 0.2)
    # arrays: only a declaration builds it in
    r = F64(2.0)
    assert not OB._large_outline(r, 0.2)
    assert OB._large_outline(r, 0.2, large_occultor=True)
    with large_occultors(True):
        assert OB._large_outline(r, 0.2)
    with large_occultors(None):
        assert not OB._large_outline(r, 0.2)
    assert not OT._large_tidal(0.5, 0.05)
    assert OT._large_tidal(0.9, 0.05)               # long axis^2 beyond the short
    assert OT._large_tidal(2.5, 0.0)
    assert not OT._large_tidal(F64(2.5), 0.0)


def test_undeclared_arrays_stay_nan_beyond_the_domain():
    """Array values are never read back: without large_occultor=True the
    two-crossing form is built, and NaN marks what it cannot take."""
    kw = dict(limb_dark="hybrid5", u=W["hybrid5"], f=0.3, theta=0.4)
    with mx.stream(mx.cpu):
        T = F64(TAU)
        host = np.array(el.flux_dev_from_tau(T, P, A_RS, 0.4, 2.0, **kw))
        bare = np.array(el.flux_dev_from_tau(T, P, A_RS, 0.4, F64(2.0), **kw))
        decl = np.array(el.flux_dev_from_tau(T, P, A_RS, 0.4, F64(2.0),
                                             large_occultor=True, **kw))
    assert np.isnan(bare).all()
    assert np.array_equal(host, decl)
    assert host.min() < -0.5


def test_flattening_is_still_checked():
    with pytest.raises(ValueError, match="flattening"):
        el.flux_dev_from_tau(F64(TAU), P, A_RS, 0.4, 2.0, limb_dark="hybrid5",
                             u=W["hybrid5"], f=1.0)


# ---------------------------------------------------------------------------
# light curves
# ---------------------------------------------------------------------------

def flux(tau, b, r, law="hybrid5", dtype=mx.float64, **kw):
    with mx.stream(mx.cpu if dtype == mx.float64 else mx.gpu):
        out = el.flux_dev_from_tau(mx.array(np.asarray(tau, np.float64), dtype=dtype),
                                   P, A_RS, b, r, limb_dark=law,
                                   u=kw.pop("u", W[law]), **kw)
        mx.eval(out)
    return np.asarray(out, dtype=np.float64)


def reference_curve(tau, law, r, f, theta, inc, e=0.0, w=math.pi / 2):
    X, Y, front = OR.sky_position(tau, P, A_RS, inc, e, w)
    x0 = X * math.cos(theta) + Y * math.sin(theta)
    y0 = -X * math.sin(theta) + Y * math.cos(theta)
    A = r / math.sqrt(1 - f)
    out = np.zeros(len(tau))
    near = front & (np.hypot(x0, y0) < 1 + A)
    out[near] = OR.law_flux_dev(law, W[law], x0[near], y0[near], A, A * (1 - f))
    return out


@pytest.mark.parametrize("r,f,theta,b,e,w", [
    (2.0, 0.3, 0.4, 0.4, 0.0, 0.0),             # covers the star
    (2.0, 0.3, 0.4, 2.6, 0.0, 0.0),             # partial at every phase
    (0.9, 0.5, 1.1, 0.3, 0.0, 0.0),             # four crossings at times
    (1.6, 0.6, 0.2, 0.0, 0.0, 0.0),
    (2.2, 0.25, 2.0, 0.5, 0.2, 1.0),
])
def test_light_curve_matches_the_reference(r, f, theta, b, e, w):
    kw = dict(f=f, theta=theta, integration="none")
    inc = math.acos(b / A_RS)
    if e > 0:
        k, h = math.sqrt(e) * math.cos(w), math.sqrt(e) * math.sin(w)
        kw.update(secosw=k, sesinw=h)
        with mx.stream(mx.cpu):
            inc = math.acos(float(el.metal._ecc_shape(*(F64(v) for v in (A_RS, b, k, h)))[2]))
    got = flux(TAU, b, r, **kw)
    ref = reference_curve(TAU, "hybrid5", r, f, theta, inc, e, w if e > 0 else math.pi / 2)
    assert ref.min() < -0.01
    assert np.abs(got - ref).max() < 1e-12
    got32 = flux(TAU, b, r, dtype=mx.float32, **kw)
    assert np.abs(got32 - ref).max() < 3e-6


@pytest.mark.parametrize("q,b,tw,e,om,mu", [
    (0.04, 0.4, 0.0, 0.0, 1.57, None),
    (0.05, 0.6, 0.5, 0.0, 1.57, None),
    (0.03, 0.3, 0.2, 0.2, 2.0, None),
    (0.04, 0.4, 0.0, 0.0, 1.57, 0.5),
])
def test_tidal_light_curve_matches_the_reference(q, b, tw, e, om, mu):
    rv, a, per = 2.5, 6.0, 1.3
    orb = tidal_kh(e, om) if e else {}
    tau = np.linspace(-0.22, 0.22, 89)
    with mx.stream(mx.cpu):
        got = np.array(el.flux_dev_from_tau(
            F64(tau), per, a, b, rv, limb_dark="hybrid5", u=W["hybrid5"],
            tidal_q=q, theta=tw, mass_ratio=mu, **orb))
    ref = tidal_reference(tau, rv, q, b, "hybrid5", W["hybrid5"], a=a, per=per,
                          tw=tw, e=e, om=om, mu=mu)
    assert ref.min() < -0.5
    assert np.abs(got - ref).max() < 1e-11


def test_tidal_q_zero_is_the_large_sphere():
    with mx.stream(mx.cpu):
        T = F64(TAU)
        sph = np.array(el.flux_dev_from_tau(T, P, A_RS, 0.4, 2.5, limb_dark="hybrid5",
                                            u=W["hybrid5"]))
        tid = np.array(el.flux_dev_from_tau(T, P, A_RS, 0.4, 2.5, limb_dark="hybrid5",
                                            u=W["hybrid5"], tidal_q=0.0))
    assert np.abs(tid - sph).max() < 1e-13


# ---------------------------------------------------------------------------
# kinks and exposures
# ---------------------------------------------------------------------------

def _ref_count(phi, r, f, theta, b):
    """Limb crossings of the outline at phase phi, densely sampled
    (numpy; no package code)."""
    X, Y = A_RS * math.sin(phi), -b * math.cos(phi)
    x0 = X * math.cos(theta) + Y * math.sin(theta)
    y0 = -X * math.sin(theta) + Y * math.cos(theta)
    A = r / math.sqrt(1 - f)
    psi = np.linspace(0, 2 * np.pi, 20001)
    g = (x0 + A * np.cos(psi)) ** 2 + (y0 + A * (1 - f) * np.sin(psi)) ** 2 - 1.0
    return int(np.sum(np.sign(g[1:]) != np.sign(g[:-1])))


def _ref_kinks(r, f, theta, b):
    """Where the crossing count changes, from a dense phase scan bisected
    on _ref_count."""
    phis = np.linspace(-0.8, 0.8, 1601)
    cnt = np.array([_ref_count(p, r, f, theta, b) for p in phis])
    ref = []
    for i in np.nonzero(cnt[1:] != cnt[:-1])[0]:
        lo, hi = phis[i], phis[i + 1]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if _ref_count(mid, r, f, theta, b) == cnt[i] else (lo, mid)
        ref.append(0.5 * (lo + hi))
    return np.array(ref)


KINK_CASES = [(2.0, 0.3, 0.4, 0.4), (0.9, 0.5, 1.1, 0.3)]


@pytest.mark.parametrize("r,f,theta,b", KINK_CASES)
def test_kinks_match_a_dense_scan(r, f, theta, b):
    with mx.stream(mx.cpu):
        got = np.array(OT._large_kinks(*(F64([v]) for v in (A_RS, b, r, f, theta))))[0]
    got = got[np.isfinite(got)]
    ref = _ref_kinks(r, f, theta, b)
    assert len(ref) >= 4
    assert len(got) == len(ref)
    # the scan's own resolution: 2 pi / 20001 in the outline's angle
    assert np.abs(got - ref).max() < 1e-6


@pytest.mark.parametrize("r,f,theta,b", KINK_CASES)
def test_exposures_match_the_reference(r, f, theta, b):
    """15-minute exposures around each kink, against Gauss-Legendre on the
    oracle split at the independently found kinks. The contact rule
    converges to it; at 5 nodes a piece its floor is a few 1e-7 for an
    event this deep (it scales with the depth), at 20 nodes 1e-9."""
    kt = _ref_kinks(r, f, theta, b) * P / (2 * math.pi)
    tau = (kt[:, None] + np.array([-0.6, -0.1, 0.1, 0.6]) * EXP).ravel()
    inc = math.acos(b / A_RS)
    xg, wg = np.polynomial.legendre.leggauss(40)
    ref = []
    for t in tau:
        lo, hi = t - 0.5 * EXP, t + 0.5 * EXP
        edges = [lo] + [k for k in kt if lo < k < hi] + [hi]
        tot = 0.0
        for a, c in zip(edges[:-1], edges[1:]):
            xs = 0.5 * (a + c) + 0.5 * (c - a) * xg
            tot += 0.5 * (c - a) * wg @ reference_curve(xs, "hybrid5", r, f, theta, inc)
        ref.append(tot / EXP)
    ref = np.array(ref)
    kw = dict(f=f, theta=theta, exp_time=EXP, integration="contact")
    assert np.abs(flux(tau, b, r, n_gl=20, **kw) - ref).max() < 1e-9
    assert np.abs(flux(tau, b, r, n_gl=5, **kw) - ref).max() < 1e-6


# ---------------------------------------------------------------------------
# secondary eclipses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integration", ["none", "contact"])
def test_secondary_eclipse_matches_the_oracle(integration):
    r, f, theta, b, fp = 2.0, 0.3, 0.4, 0.4, 1e-3
    tau = 0.5 * P + np.linspace(-0.25, 0.25, 61)
    kw = dict(f=f, theta=theta, fp=fp, transittype="secondary")
    if integration == "contact":
        kw.update(exp_time=EXP, integration="contact")
    with mx.stream(mx.cpu):
        got = np.array(el.flux_dev_from_tau(F64(tau), P, A_RS, b, r, **kw))
    if integration == "none":
        X, Y, _ = OR.sky_position(tau - 0.5 * P, P, A_RS, math.acos(b / A_RS))
        x0 = X * math.cos(theta) + Y * math.sin(theta)
        y0 = -X * math.sin(theta) + Y * math.cos(theta)
        A = r / math.sqrt(1 - f)
        area = -OR.columns(x0, y0, A, A * (1 - f), ())[..., 0]
        ref = fp * (1.0 - area / (math.pi * r * r))
        assert np.abs(got - ref).max() < 1e-14
    assert got.min() == pytest.approx(fp * (1 - 1 / (r * r)), abs=1e-14)


# ---------------------------------------------------------------------------
# TransitModel
# ---------------------------------------------------------------------------

def _params(kind):
    p = el.TransitParams()
    p.t0, p.per, p.a = 0.0, P, A_RS
    p.inc = math.degrees(math.acos(0.6 / A_RS))
    p.ecc, p.w = 0.0, 90.0
    p.limb_dark, p.u = "hybrid5", W["hybrid5"]
    if kind == "oblate":
        p.rp, p.f, p.theta = 2.2, 0.25, 20.0
    else:
        p.rp, p.tidal_q, p.theta = 2.5, 0.04, 10.0
    return p


@pytest.mark.parametrize("kind", ["oblate", "tidal"])
@pytest.mark.parametrize("kw", [{}, dict(exp_time=EXP, integration="contact"),
                                dict(exp_time=EXP, supersample_factor=5)],
                         ids=["none", "contact", "super"])
def test_transit_model(kind, kw):
    p = _params(kind)
    t = np.linspace(-0.25, 0.25, 301)
    m = el.TransitModel(p, t, dtype=mx.float64, **kw)
    lc = m.light_curve(p)
    assert m._large is True
    assert lc.min() < 0.5 and np.isfinite(lc).all()
    if not kw:
        shape = dict(f=p.f) if kind == "oblate" else dict(tidal_q=p.tidal_q)
        ref = 1.0 + flux(t, 0.6, p.rp, theta=math.radians(p.theta), **shape)
        assert np.abs(lc - ref).max() < 1e-13
    m32 = el.TransitModel(p, t, dtype=mx.float32, **kw)
    assert np.abs(m32.light_curve(p) - lc).max() < 3e-6
    sets = [copy.copy(p) for _ in range(3)]
    for j, s in enumerate(sets):
        s.rp = p.rp * (1.0 + 0.01 * j)
    assert np.abs(m.light_curves(sets)[0] - lc).max() < 1e-13


@pytest.mark.parametrize("kind", ["oblate", "tidal"])
def test_transit_model_gradient(kind):
    p = _params(kind)
    p.ecc, p.w = 0.1, 60.0
    m = el.TransitModel(p, np.linspace(-0.25, 0.25, 301), dtype=mx.float64)

    def loss(rp):
        q = copy.copy(p)
        q.rp = rp
        return mx.sum(m.light_curve_mx(q))
    with mx.stream(mx.cpu):
        g = float(mx.grad(loss)(F64(p.rp)))
        fd = (float(loss(F64(p.rp + 1e-6))) - float(loss(F64(p.rp - 1e-6)))) / 2e-6
    assert abs(g - fd) < 1e-6 * abs(fd)


def test_transit_model_secondary_eclipse():
    p = _params("oblate")
    p.fp, p.t_secondary = 1e-3, 0.5 * P
    t = 0.5 * P + np.linspace(-0.25, 0.25, 201)
    for dt in (mx.float64, mx.float32):
        lc = el.TransitModel(p, t, dtype=dt, transittype="secondary").light_curve(p)
        r2 = p.rp * p.rp
        assert lc.min() == pytest.approx(1.0 + p.fp * (1.0 - 1.0 / r2), abs=1e-7)


def test_small_planets_keep_their_form():
    """A planet inside the domain leaves the model's flag unset: the
    two-crossing columns and the kernels, as before."""
    p = _params("oblate")
    p.rp = 0.1
    m = el.TransitModel(p, np.linspace(-0.1, 0.1, 51), dtype=mx.float64)
    m.light_curve(p)
    assert m._large is None


# ---------------------------------------------------------------------------
# the fp32 Metal kernels
# ---------------------------------------------------------------------------

GPU = el.metal.metal_available()


def _kflux(tau, b, r, dtype, use_metal=True, **kw):
    """flux_dev_from_tau, fp32 on the GPU (the kernels unless use_metal is
    False) or fp64 on the CPU."""
    from elome.oblate_tau import flux_dev_from_tau_oblate
    with mx.stream(mx.gpu if dtype == mx.float32 else mx.cpu):
        T = mx.array(np.asarray(tau, np.float64), dtype=dtype)
        out = el.flux_dev_from_tau(T, P, A_RS, b, r, limb_dark="hybrid5",
                                   u=W["hybrid5"], **kw) if use_metal else None
        if not use_metal:
            mode = {"none": el.metal._INT_NONE, "contact": el.metal._INT_CONTACT,
                    "supersample": el.metal._INT_SUPER}[kw.pop("integration", "contact")]
            tidal = "tidal_q" in kw
            out = flux_dev_from_tau_oblate(
                T, P, A_RS, b, r, kw.pop("tidal_q") if tidal else kw.pop("f"),
                kw.pop("theta", 0.0), "hybrid5", list(W["hybrid5"]),
                kw.pop("exp_time", 0.0), mode, kw.pop("n_gl", 5),
                kw.pop("n_sub", 1), k=kw.pop("secosw", None),
                h=kw.pop("sesinw", None), use_metal=False, tidal=tidal)
        mx.eval(out)
    return np.asarray(out, dtype=np.float64)


KCASES = [dict(f=0.3, theta=0.4), dict(f=0.5, theta=1.1),
          dict(tidal_q=0.04, theta=0.2), dict(tidal_q=0.04, theta=0.2, secosw=0.3, sesinw=0.2),
          dict(f=0.3, theta=0.4, secosw=0.3, sesinw=0.2)]
KIDS = ["oblate", "four-crossing", "tidal", "tidal-ecc", "oblate-ecc"]
KRULES = [dict(integration="none"), dict(exp_time=EXP, integration="contact"),
          dict(exp_time=EXP, integration="supersample", n_sub=7)]


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("rule", KRULES, ids=["none", "contact", "super"])
@pytest.mark.parametrize("case", KCASES, ids=KIDS)
def test_kernel_matches_fp64(case, rule):
    r, b = (0.9, 0.3) if case.get("f") == 0.5 else (2.0, 0.4)
    kw = dict(case, **rule)
    ref = _kflux(TAU, b, r, mx.float64, **kw)
    got = _kflux(TAU, b, r, mx.float32, **kw)
    assert np.abs(ref).max() > 0.01
    assert np.abs(got - ref).max() < 3e-6
    # the fp32 graph and the kernels compute the same function
    graph = _kflux(TAU, b, r, mx.float32, use_metal=False, **dict(kw))
    assert np.abs(got - graph).max() < 3e-6


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("case", KCASES[:3], ids=KIDS[:3])
def test_kernel_basis_matches_fp64(case):
    r, b = (0.9, 0.3) if case.get("f") == 0.5 else (2.0, 0.4)
    out = {}
    for dt, st in ((mx.float64, mx.cpu), (mx.float32, mx.gpu)):
        with mx.stream(st):
            B = el.flux_dev_from_tau(mx.array(TAU, dtype=dt), P, A_RS, b, r,
                                     limb_dark="hybrid5", ld_basis=True, **case)
            mx.eval(B)
        out[dt] = np.asarray(B, dtype=np.float64)
    scale = np.maximum(1.0, np.abs(out[mx.float64]))
    assert (np.abs(out[mx.float32] - out[mx.float64]) / scale).max() < 3e-6


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("rule", KRULES[:2], ids=["none", "contact"])
@pytest.mark.parametrize("case", KCASES, ids=KIDS)
def test_kernel_gradients_match_fp64(case, rule):
    """d/d(period, a, b, r, shape, theta, weights) of a weighted sum: the
    kernels' VJP against fp64 autodiff of the graph."""
    r, b = (0.9, 0.3) if case.get("f") == 0.5 else (2.0, 0.4)
    shape_key = "f" if "f" in case else "tidal_q"
    ct = np.random.default_rng(3).normal(size=TAU.size)
    rest = {k: v for k, v in case.items() if k not in (shape_key, "theta")}

    def grads(dt, st):
        with mx.stream(st):
            T, C = mx.array(TAU, dtype=dt), mx.array(ct, dtype=dt)

            def L(v):
                kw = dict(rest, large_occultor=True, **rule)
                kw[shape_key] = v[4]
                return mx.sum(C * el.flux_dev_from_tau(
                    T, v[0], v[1], v[2], v[3], limb_dark="hybrid5",
                    u=v[6:], theta=v[5], **kw))
            v = mx.array([P, A_RS, b, r, case[shape_key], case["theta"]]
                         + list(W["hybrid5"]), dtype=dt)
            g = mx.grad(L)(v)
            mx.eval(g)
        return np.asarray(g, dtype=np.float64)
    g64, g32 = grads(mx.float64, mx.cpu), grads(mx.float32, mx.gpu)
    scale = np.abs(g64).max()
    assert (np.abs(g32 - g64) / scale).max() < 2e-4, (g32, g64)


@pytest.mark.skipif(not GPU, reason="needs Metal")
def test_small_planets_keep_their_kernel_sources():
    """The general form is built only into a large planet's kernels: the
    others' sources hold none of it."""
    from elome import metal_oblate as MO
    for orbit in ("circ", "ecc", "tri", "triecc"):
        small = MO._header("hybrid5", orbit)
        assert "ob_lg_" not in small and "ob_cols_lg" not in small
        assert small == MO._header("hybrid5", orbit, False)
        big = MO._header("hybrid5", orbit, True)
        assert "ob_cols_bd_lg" in big
        for vjp, body in ((False, MO._OB_FWD), (True, MO._OB_VJP)):
            src = MO._src(body, orbit, "hybrid5", False, vjp)
            assert "ob_cols_lg" not in src and "ob_cols_bd_lg" not in src
            assert "ob_cols" not in src or "_lg(" not in src
            big_src = MO._src(body, orbit, "hybrid5", False, vjp, True)
            assert "ne < 4" in big_src and "ne < 4" not in src


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("kind", ["oblate", "tidal"])
def test_transit_model_fp32_takes_the_kernels(kind, monkeypatch):
    p = _params(kind)
    t = np.linspace(-0.25, 0.25, 301)
    from elome import metal_oblate as MO
    calls = []
    orig = MO.flux_dev_from_tau_oblate_kernel

    def spy(*a, **k):
        calls.append(k.get("large"))
        return orig(*a, **k)
    monkeypatch.setattr(MO, "flux_dev_from_tau_oblate_kernel", spy)
    lc32 = el.TransitModel(p, t, dtype=mx.float32).light_curve(p)
    lc64 = el.TransitModel(p, t, dtype=mx.float64).light_curve(p)
    assert calls and all(calls)
    assert np.abs(lc32 - lc64).max() < 3e-6


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("r,f,theta,b", KINK_CASES)
def test_kink_kernel_matches_the_graph(r, f, theta, b):
    from elome import metal_oblate as MO
    with mx.stream(mx.gpu):
        v = [mx.array([x], dtype=mx.float32) for x in (A_RS, b, r, f, theta)]
        got = np.array(MO.large_kinks_kernel(*v))[0]
    ref = _ref_kinks(r, f, theta, b)
    got = got[np.isfinite(got)]
    assert len(got) == len(ref)
    assert np.abs(got - ref).max() < 3e-5


ECL_CASES = [dict(r=2.0, f=0.3, theta=0.4, b=0.4), dict(r=0.9, f=0.5, theta=1.1, b=0.3),
             dict(r=2.0, f=0.3, theta=0.4, b=0.4, secosw=0.3, sesinw=0.2)]


def _ecl(dtype, **kw):
    tau = 0.5 * P + np.linspace(-0.25, 0.25, 401)
    with mx.stream(mx.gpu if dtype == mx.float32 else mx.cpu):
        out = el.flux_dev_from_tau(mx.array(tau, dtype=dtype), P, A_RS, kw.pop("b"),
                                   kw.pop("r"), transittype="secondary", fp=1.0, **kw)
        mx.eval(out)
    return np.asarray(out, dtype=np.float64)


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("rule", KRULES, ids=["none", "contact", "super"])
@pytest.mark.parametrize("case", ECL_CASES, ids=["oblate", "four-crossing", "ecc"])
def test_eclipse_kernel_matches_fp64(case, rule):
    """The visible fraction (fp = 1): float32's own error, ~1e-6 at the
    four-crossing case's limb tangencies (the fp32 graph's too)."""
    ref = _ecl(mx.float64, **dict(case, **rule))
    got = _ecl(mx.float32, **dict(case, **rule))
    assert ref.min() < 0.9
    assert np.abs(got - ref).max() < 3e-6


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("rule", KRULES[:2], ids=["none", "contact"])
def test_eclipse_kernel_gradients_match_fp64(rule):
    tau = 0.5 * P + np.linspace(-0.25, 0.25, 401)
    ct = np.random.default_rng(1).normal(size=tau.size)

    def grads(dt, st):
        with mx.stream(st):
            T, C = mx.array(tau, dtype=dt), mx.array(ct, dtype=dt)

            def L(v):
                return mx.sum(C * el.flux_dev_from_tau(
                    T, v[0], v[1], v[2], v[3], f=v[4], theta=v[5],
                    transittype="secondary", fp=1.0, large_occultor=True,
                    secosw=0.3, sesinw=0.2, **rule))
            g = mx.grad(L)(mx.array([P, A_RS, 0.4, 2.0, 0.3, 0.4], dtype=dt))
            mx.eval(g)
        return np.asarray(g, dtype=np.float64)
    g64, g32 = grads(mx.float64, mx.cpu), grads(mx.float32, mx.gpu)
    assert np.abs(g32 - g64).max() < 2e-5 * np.abs(g64).max()


@pytest.mark.skipif(not GPU, reason="needs Metal")
def test_small_planets_keep_their_eclipse_kernel_sources():
    from elome import metal_oblate as MO
    for orbit in ("circ", "ecc"):
        small = MO._ecl_ob_header(orbit)
        assert "_lg" not in small and small == MO._ecl_ob_header(orbit, False)
        assert "ob_ecl_vis_d_lg" in MO._ecl_ob_header(orbit, True)
        for body in (MO._ECL_OB_FWD, MO._ECL_OB_VJP):
            assert "_lg(" not in MO._ecl_ob_src(body, orbit)
            assert "_lg(" in MO._ecl_ob_src(body, orbit, True)
        for body in (MO._ECL_OB_C_FWD, MO._ECL_OB_C_VJP):
            assert "ne < 4" in MO._ecl_ob_c_src(body, orbit, True)
            assert "ne < 4" not in MO._ecl_ob_c_src(body, orbit)
            # the skip reads the kinks, not the transit's four contacts
            assert "sfull" in MO._ecl_ob_c_src(body, orbit, True)
            assert "cs[y * 4u" not in MO._ecl_ob_c_src(body, orbit, True)
            assert "sfull" not in MO._ecl_ob_c_src(body, orbit)


def _ecl_chains(dtype, a, b, r, f, theta, **kw):
    """Several chains in one call: (n, 1) parameters over (n, npts) times."""
    tau = 0.5 * P + np.linspace(-0.25, 0.25, 401)
    col = (lambda v: mx.array(np.asarray(v, np.float64)[:, None], dtype=dtype))
    with mx.stream(mx.gpu if dtype == mx.float32 else mx.cpu):
        T = mx.array(np.tile(tau, (len(a), 1)), dtype=dtype)
        out = el.flux_dev_from_tau(T, P, col(a), col(b), col(r), f=col(f),
                                   theta=col(theta), transittype="secondary",
                                   fp=1.0, large_occultor=True, **kw)
        mx.eval(out)
    return np.asarray(out, dtype=np.float64)


ECL_CHAINS = [  # several chains of different sizes; one with six kinks
    dict(a=[8.0, 8.0, 4.0], b=[0.4, 0.3, 0.2], r=[2.0, 0.9, 1.5],
         f=[0.3, 0.5, 0.3], theta=[0.4, 1.1, 0.4]),
    dict(a=[A_RS], b=[0.0], r=[0.5], f=[0.5], theta=[0.5 * math.pi]),
]


@pytest.mark.skipif(not GPU, reason="needs Metal")
@pytest.mark.parametrize("rule", KRULES, ids=["none", "contact", "super"])
@pytest.mark.parametrize("case", ECL_CHAINS, ids=["chains", "six-kinks"])
def test_eclipse_kernel_chains_match_fp64(case, rule):
    """Each chain's exposures are skipped outside its own kinks: the first
    and the last finite one. The six-kink outline, which hides the whole
    star, carries float32's own ~4e-6 (the fp32 graph's too)."""
    ref = _ecl_chains(mx.float64, **case, **rule)
    got = _ecl_chains(mx.float32, **case, **rule)
    assert ref.min() < 0.9
    assert np.abs(got - ref).max() < (3e-6 if len(case["a"]) > 1 else 6e-6)


def test_transit_model_traced_ecc_keeps_a_large_oblate_outline():
    """The orbit shapes a locked planet's outline only: an oblate planet's
    form is chosen from rp and f, whether or not ecc can be read."""
    p = _params("oblate")
    t = np.linspace(-0.25, 0.25, 301)
    with mx.stream(mx.cpu):
        m = el.TransitModel(p, t, dtype=mx.float64)
        lc = m.light_curve(p)

        def traced(e):
            q = copy.copy(p)
            q.ecc = e
            return m.light_curve_mx(q)
        got = np.asarray(mx.compile(traced)(mx.array(0.0, dtype=mx.float64)))
    assert lc.min() < 0.5 and np.isfinite(got).all()
    assert np.abs(got - lc).max() < 1e-12
