"""A planet with a moon through TransitModel (params.moon_r): the light curve
against the photometry at independently computed positions, the planet
alone as the moon vanishes, exposures, gradients, float32 far from t0, and
the parameter checks."""

import copy
import math

import mlx.core as mx
import numpy as np
import pytest

import elome
import test_moons as TM
from elome import moons

HYB = ("hybrid5", [0.2, 0.15, 0.1, 0.05, 0.1])
QUAD = ("quadratic", [0.4, 0.25])
EXP = 30.0 / 1440.0


def system(law=HYB, ecc=0.1, moon_ecc=0.05, **over):
    p = elome.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc, p.ecc, p.w = 0.2, 30.0, 0.08, 60.0, 89.7, ecc, 70.0
    p.limb_dark, p.u = law
    p.moon_r, p.moon_a, p.moon_per, p.moon_q = 0.35, 6.0, 0.9, 0.02
    p.moon_inc, p.moon_node, p.moon_phase = 89.0, 10.0, 40.0
    p.moon_ecc, p.moon_w = moon_ecc, 30.0
    for k, v in over.items():
        setattr(p, k, v)
    return p


def windows(p, epochs=(0, 3), half=0.4, step=2.0 / 1440.0):
    return np.concatenate([p.t0 + k * p.per + np.arange(-half, half, step) for k in epochs])


def reference(p, t):
    """The photometry at moons.py-independent positions (rotation matrices)."""
    d = dict(t0=p.t0, per=p.per, a=p.a, inc=math.radians(p.inc), ecc=p.ecc,
             w=math.radians(p.w), a_ps=p.moon_a * p.rp, q=p.moon_q, moon_per=p.moon_per,
             moon_inc=math.radians(p.moon_inc), node=math.radians(p.moon_node),
             moon_ecc=p.moon_ecc, moon_w=math.radians(p.moon_w),
             phase=math.radians(p.moon_phase))
    P, M, _ = TM.ref_positions(t, d)
    with mx.stream(mx.cpu):
        f = lambda v: mx.array(v, dtype=mx.float64)
        args = (f(P[0]), f(P[1]), f(M[0]), f(M[1]), f(p.rp), f(p.rp * p.moon_r))
        fronts = dict(front_p=f(P[2]) > 0, front_m=f(M[2]) > 0)
        if p.limb_dark == "quadratic":
            out = moons.flux_dev_moon_quad(*args, *p.u, **fronts)
        else:
            out = moons.flux_dev_moon(*args, p.u, p.limb_dark, **fronts)
        return 1.0 + np.array(out)


@pytest.mark.parametrize("law", [HYB, QUAD])
@pytest.mark.parametrize("ecc,moon_ecc", [(0.0, 0.0), (0.1, 0.05)])
def test_light_curve_matches_the_photometry_at_independent_positions(law, ecc, moon_ecc):
    p = system(law, ecc, moon_ecc)
    t = windows(p)
    F = elome.TransitModel(p, t, dtype=mx.float64).light_curve(p)
    assert np.abs(F - reference(p, t)).max() < 1e-13
    assert F.min() < 1.0 - 1e-3                     # a transit, with the moon's dip


@pytest.mark.parametrize("law", [HYB, QUAD])
def test_a_vanishing_moon_leaves_the_planet(law):
    p = system(law, moon_r=0.0, moon_q=0.0)
    t = windows(p)
    q = elome.TransitParams()
    for k in ("t0", "per", "rp", "a", "inc", "ecc", "w", "limb_dark", "u"):
        setattr(q, k, getattr(p, k))
    F = elome.TransitModel(p, t, dtype=mx.float64).light_curve(p)
    G = elome.TransitModel(q, t, dtype=mx.float64).light_curve(q)
    assert np.abs(F - G).max() < 2e-14       # the orbit by the moon route's own split


def test_defaults_are_a_coplanar_circular_moon_in_front_at_t0():
    p = system(moon_ecc=0.0, moon_inc=None, moon_node=None, moon_phase=None, moon_w=None)
    q = system(moon_ecc=0.0, moon_inc=p.inc, moon_node=0.0, moon_phase=0.0, moon_w=0.0)
    q.moon_q = p.moon_q = None
    t = windows(p)
    m = elome.TransitModel(p, t, dtype=mx.float64)
    q.moon_q = 0.0
    assert np.array_equal(m.light_curve(p), elome.TransitModel(q, t, dtype=mx.float64).light_curve(q))


def test_the_far_side_of_the_orbit_is_flat():
    p = system()
    t = p.t0 + 0.5 * p.per + np.linspace(-0.5, 0.5, 201)
    assert np.all(elome.TransitModel(p, t, dtype=mx.float64).light_curve(p) == 1.0)


def midpoint(p, t, n=1500):
    off = (np.arange(n) + 0.5) / n * EXP - 0.5 * EXP
    tt = (t[:, None] + off[None, :]).ravel()
    return elome.TransitModel(p, tt, dtype=mx.float64).light_curve(p).reshape(t.size, n).mean(axis=1)


@pytest.mark.parametrize("law", [HYB, QUAD])
def test_the_contact_rule_against_a_converged_quadrature(law):
    p = system(law, ecc=0.0, moon_ecc=0.0, moon_a=4.0, moon_per=0.6, moon_inc=89.5)
    t = windows(p, epochs=(0, 1), step=EXP)
    R = midpoint(p, t)
    errs = []
    for n_gl in (5, 7):
        m = elome.TransitModel(p, t, exp_time=EXP, integration="contact", n_gl=n_gl, dtype=mx.float64)
        errs.append(np.abs(m.light_curve(p) - R).max())
    assert errs[1] < 1e-8 and errs[0] < 5e-8, errs          # measured 4.3e-9, 2.1e-8
    # an unsplit rule is far worse there
    m7 = elome.TransitModel(p, t, exp_time=EXP, supersample_factor=7, dtype=mx.float64)
    assert np.abs(m7.light_curve(p) - R).max() > 100 * errs[1]


def test_seven_kinks_in_one_exposure():
    """A large, fast moon whose exposures each hold up to seven kinks (both
    discs' limb contacts, the discs' inner contact, both corners crossing
    the limb): every one is a split point, and a merged corner crossing the
    limb takes none (with six splits these were 4.9e-6 off)."""
    p = system(HYB, ecc=0.0, moon_ecc=0.0, t0=0.0, per=3.0, a=15.0, rp=0.1, inc=89.0,
               moon_a=3.0, moon_r=0.6, moon_per=0.4, moon_q=0.0, moon_inc=89.5,
               moon_node=5.0, moon_phase=200.0)
    t = np.array([-0.036, -0.032, -0.028, -0.004])
    R = midpoint(p, t, n=4000)
    F = elome.TransitModel(p, t, exp_time=EXP, integration="contact", dtype=mx.float64).light_curve(p)
    assert np.abs(F - R).max() < 5e-8                      # measured 2.6e-8


@pytest.mark.parametrize("law", [HYB, QUAD])
@pytest.mark.parametrize("dtype", [mx.float64, mx.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize("contact", [False, True])
def test_a_moon_of_zero_size_has_finite_gradients(law, dtype, contact):
    """moon_r = 0 (the prior's edge) and below float32's range: the discs'
    closed forms have 0/0 derivatives at r = 0, which such a moon never
    reaches. Its flux's derivative in moon_r vanishes there."""
    p = system(law, moon_phase=0.0)                # in front of the planet at t0
    t = windows(p, epochs=(0,), step=EXP)
    kw = dict(exp_time=EXP, integration="contact", n_gl=5) if contact else {}
    m = elome.TransitModel(p, t, dtype=dtype, **kw)
    names = ["moon_r", "moon_a", "moon_phase", "rp"]

    def loss(*vals):
        q = copy.copy(p)
        for n, v in zip(names, vals):
            setattr(q, n, v)
        return mx.sum(m.light_curve_mx(q))
    for r0 in (0.0, 1e-32):
        x0 = [mx.array(v, dtype=dtype) for v in (r0, p.moon_a, p.moon_phase, p.rp)]
        with mx.stream(mx.cpu if dtype == mx.float64 else mx.gpu):
            g = [v.item() for v in mx.grad(loss, argnums=(0, 1, 2, 3))(*x0)]
        assert np.all(np.isfinite(g)), (r0, g)
        if not contact:                            # to rounding (the lens's columns)
            assert abs(g[0]) < 1e-8


def test_the_event_search_in_blocks_is_the_same(monkeypatch):
    """The contact rule's event samples taken a few lanes at a time (their
    memory bounded) give the same light curves, bit for bit."""
    from elome import moons_tau
    ps = sets(HYB)
    m = elome.TransitModel(ps[0], windows(ps[0], step=EXP), exp_time=EXP,
                           integration="contact", n_gl=5, dtype=mx.float64)
    whole = m.light_curves(ps)
    monkeypatch.setattr(moons_tau, "_EVENT_BLOCK", 3000)
    assert np.array_equal(m.light_curves(ps), whole)


def test_the_compiled_event_search_is_the_eager_one(monkeypatch):
    """In float32 on the GPU the frozen event search runs compiled, on
    padded lane counts: the light curves are the eager search's to
    float32's rounding, in blocks or not."""
    from elome import moons_tau
    ps = sets(HYB)
    with mx.stream(mx.gpu):
        m = elome.TransitModel(ps[0], windows(ps[0], step=EXP), exp_time=EXP,
                               integration="contact", n_gl=5, dtype=mx.float32)
        moons_tau._KERNELS.clear()
        fast = m.light_curves(ps)
        assert moons_tau._KERNELS
        monkeypatch.setattr(moons_tau, "_EVENT_BLOCK", 3000)
        blocks = m.light_curves(ps)
        monkeypatch.setattr(moons_tau, "_compiling", lambda dtype: False)
        eager = m.light_curves(ps)
    assert np.abs(fast - eager).max() < 2e-7
    assert np.abs(blocks - eager).max() < 2e-7


def test_padded_event_samples_find_the_same_kinks(monkeypatch):
    """Compiled, the event samples are padded to a quarter-octave count by
    repeating the last, which no sign change can lie between: the light
    curves are those of the unpadded count, bit for bit."""
    from elome import moons_tau
    ps = sets(HYB)
    monkeypatch.setattr(moons_tau, "sample_count", lambda *a, **k: 37)
    with mx.stream(mx.gpu):
        assert moons_tau._sample_bucket(37, mx.float32) == 40
        m = elome.TransitModel(ps[0], windows(ps[0], step=EXP), exp_time=EXP,
                               integration="contact", n_gl=5, dtype=mx.float32)
        padded = m.light_curves(ps)
        monkeypatch.setattr(moons_tau, "_sample_bucket", lambda n, dtype: int(n))
        unpadded = m.light_curves(ps)
    assert np.array_equal(padded, unpadded)


def test_the_compiled_stages_see_bucketed_shapes(monkeypatch):
    """MLX keeps a compiled trace per input shape for good, with its
    constants' buffers: shapes that followed the data (the lanes in reach,
    a batch's sample count) added one per call, until a long fit ran into
    Metal's limit on live allocations. Every frozen stage's lane count is
    a power of two (or 1), its sample count on the quarter-octave ladder."""
    from elome import moons_tau
    seen = []
    run = moons_tau._run

    def spy(fn, *args):
        leaves = []
        for a in args:
            moons_tau._spec(a, leaves)
        seen.append((fn.__name__, [tuple(v.shape) for v in leaves]))
        return run(fn, *args)

    monkeypatch.setattr(moons_tau, "_run", spy)
    rng = np.random.default_rng(5)
    with mx.stream(mx.gpu):
        for k in range(4):
            ps = [system(HYB, moon_phase=float(rng.uniform(0.0, 360.0)),
                         moon_a=float(rng.uniform(4.0, 8.0)),
                         moon_per=float(rng.uniform(0.5, 1.2))) for _ in range(3 + 2 * k)]
            m = elome.TransitModel(ps[0], windows(ps[0], step=EXP), exp_time=EXP,
                                   integration="contact", n_gl=5, dtype=mx.float32)
            m.light_curves(ps)
    t_size = windows(ps[0], step=EXP).size
    assert {name for name, _ in seen} == {"_reach_z", "_centres", "_changes", "_pick"}
    for name, shapes in seen:
        lead = {s[0] for s in shapes if s and s[1:] != (t_size,)}
        assert all(d == 1 or (d >= 8 and d & (d - 1) == 0) for d in lead), (name, shapes)
        if name == "_changes":
            n = shapes[-1][1] - 1
            assert n <= 8 or n % (1 << (n.bit_length() - 3)) == 0, shapes


def test_supersampling_averages_the_instantaneous_curve():
    p = system()
    t = windows(p, step=EXP)
    n = 5
    F = elome.TransitModel(p, t, exp_time=EXP, supersample_factor=n, dtype=mx.float64).light_curve(p)
    off = np.linspace(-0.5 * EXP, 0.5 * EXP, n)
    G = elome.TransitModel(p, (t[:, None] + off).ravel(), dtype=mx.float64).light_curve(p).reshape(t.size, n)
    assert np.abs(F - G.mean(axis=1)).max() < 1e-15


NAMES = ["t0", "per", "rp", "a", "inc", "moon_r", "moon_a", "moon_per", "moon_q",
         "moon_inc", "moon_node", "moon_phase", "moon_ecc", "moon_w"]


@pytest.mark.parametrize("contact", [False, True])
def test_gradients_through_light_curve_mx(contact):
    """Every moon field differentiable; under the contact rule the kinks
    move with the parameters, so the gradient is the evaluated quadrature's."""
    p = system()
    t = windows(p, epochs=(0, 4), step=EXP if contact else 4.0 / 1440.0)
    kw = dict(exp_time=EXP, integration="contact", n_gl=5) if contact else {}
    m = elome.TransitModel(p, t, **{"dtype": mx.float64, **kw})
    wts = np.random.default_rng(0).normal(size=t.size)
    base = {n: float(getattr(p, n)) for n in NAMES}

    def loss(vals):
        q = copy.copy(p)
        for n, v in zip(NAMES, vals):
            setattr(q, n, v)
        return mx.sum(m.light_curve_mx(q) * mx.array(wts, dtype=mx.float64))

    with mx.stream(mx.cpu):
        x0 = [mx.array(base[n], dtype=mx.float64) for n in NAMES]
        g = mx.grad(lambda *v: loss(v), argnums=tuple(range(len(NAMES))))(*x0)
        for i, n in enumerate(NAMES):
            h = 1e-8 * max(1.0, abs(base[n])) if n in ("per", "moon_per", "t0") else \
                1e-6 * max(1.0, abs(base[n]))
            up = [mx.array(base[k] + (h if k == n else 0.0), dtype=mx.float64) for k in NAMES]
            dn = [mx.array(base[k] - (h if k == n else 0.0), dtype=mx.float64) for k in NAMES]
            fd = (loss(up).item() - loss(dn).item()) / (2 * h)
            gi = g[i].item()
            assert np.isfinite(gi) and abs(gi - fd) <= 2e-4 * max(abs(fd), 1e-3), (n, gi, fd)


@pytest.mark.parametrize("law,tol", [(HYB, 1e-7), (QUAD, 5e-7)])
def test_float32_holds_far_from_t0(law, tol):
    """120 orbits from t0 at a BJD-sized epoch: the moon's split phase keeps
    float32 at its photometry's own level (measured 3.1e-8 and 2.1e-7; the
    quadratic disc's own floor is ~3e-7)."""
    p = system(law, ecc=0.0, moon_ecc=0.0, t0=2459000.2)
    t = windows(p, epochs=(0, 40, 120))
    F64 = elome.TransitModel(p, t, dtype=mx.float64).light_curve(p)
    F32 = elome.TransitModel(p, t, dtype=mx.float32).light_curve(p)
    assert np.abs(F32 - F64).max() < tol


@pytest.mark.parametrize("change,msg", [
    (dict(moon_r=None), "set params.moon_r"),
    (dict(limb_dark="polynomial", u=[0.3, 0.1, 0.05]), "hybrid law"),
    (dict(spots=np.array([[0.0, 0.0, 10.0, 0.5]]), prot=10.0), "spherical planet"),
    (dict(ring_in=1.5, ring_out=2.0, ring_f=0.5), "spherical planet"),
    (dict(f=0.1), "spherical planet"),
])
def test_construction_checks(change, msg):
    p = system(**change)
    with pytest.raises(ValueError, match=msg):
        elome.TransitModel(p, windows(p), dtype=mx.float64)


def test_evaluation_checks():
    p = system()
    t = windows(p)
    with pytest.raises(ValueError, match="primary-transit"):
        elome.TransitModel(system(fp=1e-4), t, transittype="secondary", dtype=mx.float64)
    m = elome.TransitModel(p, t, dtype=mx.float64)
    with pytest.raises(ValueError, match="outside the planet"):
        m.light_curve(system(moon_a=1.2))
    with pytest.raises(ValueError, match="moon_r changed"):
        q = system()
        for k in ("moon_r", "moon_a", "moon_per", "moon_q", "moon_inc", "moon_node",
                  "moon_phase", "moon_ecc", "moon_w"):
            setattr(q, k, None)
        m.light_curve(q)
    with pytest.raises(ValueError, match="outside the planet"):
        m.light_curves([p, system(moon_a=1.2)])
    for change, msg in [(dict(moon_per=0.0), "moon_per must be > 0"),
                        (dict(moon_per=-0.9), "moon_per must be > 0"),
                        (dict(moon_per=np.nan), "finite"), (dict(moon_node=np.inf), "finite"),
                        (dict(moon_phase=np.nan), "finite"), (dict(moon_w=np.nan), "finite"),
                        (dict(moon_inc=np.nan), "finite")]:
        with pytest.raises(ValueError, match=msg):
            m.light_curve(system(**change))
        with pytest.raises(ValueError, match=msg):
            m.light_curves([p, system(**change)])
    for bad in (0.0, -0.9, np.nan):
        with pytest.raises(ValueError, match="moon_per must be finite and > 0"):
            elome.TransitModel(system(moon_per=bad), t, dtype=mx.float64)


def sets(law):
    """Four parameter sets around system(law): eccentric and circular,
    a default moon_inc, a massless moon, a moon behind the planet."""
    return [system(law),
            system(law, ecc=0.0, moon_ecc=0.0, moon_inc=None, moon_q=0.0),
            system(law, rp=0.1, moon_r=0.2, moon_a=4.5, moon_per=0.7, moon_phase=200.0,
                   moon_node=-30.0, moon_w=120.0, per=30.001),
            system(law, t0=0.21, inc=89.9, moon_inc=92.0, moon_ecc=0.2)]


@pytest.mark.parametrize("law", [HYB, QUAD])
@pytest.mark.parametrize("kw", [{}, dict(exp_time=EXP, integration="contact", n_gl=5),
                                dict(exp_time=EXP, supersample_factor=3)])
def test_light_curves_matches_light_curve_per_set(law, kw):
    ps = sets(law)
    t = windows(ps[0], step=EXP)
    m = elome.TransitModel(ps[0], t, **{"dtype": mx.float64, **kw})
    F = m.light_curves(ps)
    G = np.stack([m.light_curve(p) for p in ps])
    assert F.shape == (len(ps), t.size)
    assert np.abs(F - G).max() < 1e-14
    assert np.all(F.min(axis=1) < 1.0 - 1e-3)


def test_light_curves_takes_array_valued_params():
    ps = sets(HYB)
    t = windows(ps[0])
    m = elome.TransitModel(ps[0], t, dtype=mx.float64)
    q = copy.copy(ps[0])
    for name in ("t0", "per", "rp", "inc", "ecc", "moon_r", "moon_a", "moon_per",
                 "moon_q", "moon_node", "moon_phase", "moon_ecc", "moon_w"):
        setattr(q, name, np.array([getattr(p, name) for p in ps], dtype=np.float64))
    q.moon_inc = None                      # each set's own inc
    ref = [copy.copy(p) for p in ps]
    for r in ref:
        r.moon_inc = r.inc
    assert np.abs(m.light_curves(q) - m.light_curves(ref)).max() < 1e-15


def test_light_curves_in_float32():
    ps = [system(HYB, ecc=0.0, moon_ecc=0.0, t0=2459000.2),
          system(HYB, ecc=0.0, moon_ecc=0.0, t0=2459000.2, moon_phase=120.0)]
    t = windows(ps[0], epochs=(0, 40))
    F64 = elome.TransitModel(ps[0], t, dtype=mx.float64).light_curves(ps)
    F32 = elome.TransitModel(ps[0], t, dtype=mx.float32).light_curves(ps)
    assert np.abs(F32 - F64).max() < 2e-7


@pytest.mark.parametrize("law", ["hybrid4", "quadratic"])
def test_a_disc_inside_the_other_is_the_union_of_the_larger(law):
    """Where one disc lies wholly inside the other the light curve takes
    the larger disc alone (moons_tau._photometry): the lens is then the
    smaller disc, on the star or across its limb."""
    from elome import moons
    from elome.hybrid import declared, get_law
    rng = np.random.default_rng(2)
    n = 400
    zc, th = rng.uniform(0.0, 1.1, n), rng.uniform(0, 2 * np.pi, n)
    rp, rs = rng.uniform(0.05, 0.3, n), rng.uniform(0.01, 0.3, n)
    d = np.abs(rp - rs) * rng.uniform(0.0, 0.999, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    xp, yp = zc * np.cos(th), zc * np.sin(th)
    with mx.stream(mx.cpu), declared(False):
        v = [mx.array(a, dtype=mx.float64) for a in (xp, yp, rp, xp + d * np.cos(ph),
                                                     yp + d * np.sin(ph), rs)]
        small = [mx.where(v[5] <= v[2], v[3 + j], v[j]) for j in range(3)]
        if law == "quadratic":
            lens = moons.lens_flux_quad(*v, 0.4, 0.25)
            disc = moons.disc_flux_quad(*small, 0.4, 0.25)
        else:
            lens = mx.stack(moons.lens_shape_cols(*v, get_law(law)), -1)
            disc = mx.stack(moons.disc_shape_cols(*small, get_law(law)), -1)
        assert np.abs(np.array(lens) + np.array(disc)).max() < 1e-13


def test_the_event_screen_changes_nothing(monkeypatch):
    """The contact rule searches for kinks only on the lanes whose exposure
    may hold one (moons_tau._screen); every sign change it could find is
    kept, so the light curves are those of a search on every lane, bit for
    bit."""
    from elome import moons_tau
    for law, fast in ((HYB, False), (QUAD, True)):
        p = system(law, moon_per=0.15 if fast else 0.9, moon_r=0.8 if fast else 0.4)
        t = windows(p, epochs=(0, 2), step=EXP)
        for dt in (mx.float64, mx.float32):
            with mx.stream(mx.cpu if dt == mx.float64 else mx.gpu):
                m = elome.TransitModel(p, t, exp_time=EXP, integration="contact", dtype=dt)
                with_screen = np.array(m.light_curve(p))
                with monkeypatch.context() as mp:
                    mp.setattr(moons_tau, "_screen",
                               lambda Q, cols, hw0, screen, dtype: np.arange(cols[0].shape[0]))
                    every_lane = np.array(m.light_curve(p))
            assert np.array_equal(with_screen, every_lane)
