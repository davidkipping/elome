"""Ringed planets on an orbit: sky positions, kinks, exposures.

``metal.flux_dev_from_tau(..., ring_in=, ...)`` and ``TransitModel`` with
ring parameters delegate here. The light curve is ``rings.shape_cols_ring``
at the planet's sky position in its principal frame (sky frame and theta
convention: ``oblate_tau``), integrated over each exposure. This is the
graph (fp64 on the CPU stream), or for fp32 data on the GPU the fused
kernels of ``metal_rings``.

**Kinks.** The light curve is smooth except where an outline -- the planet
or a ring edge -- is tangent to the stellar limb, i.e. where its number of
limb crossings changes: first and last contact, the planet fully on the
disc, a nearly edge-on ring going from two crossings to four and back, a
ring edge larger than the star closing round it. Each outline is an
ellipse, the oblate outline of radius sqrt(A B) and flattening 1 - B / A,
so its kinks are ``oblate_tau._large_kinks``' (``metal_oblate.
large_kinks_kernel``'s in float32): the crossings counted in closed form,
the samples refined wherever the count or the discriminant changes sign
and at the discriminant's extrema near zero, which finds the brief
two-four-two episodes of a nearly edge-on ring that fall between samples
(at most oblate_tau._N_EVENTS per outline). Kinks are split points of the exposure
quadrature only, detached, as the spherical and oblate contacts are.

**Exposures.** ``integration="contact"`` splits each exposure window at
the kinks that fall inside it and integrates each piece by Gauss-Legendre.
A nearly edge-on ring can crowd up to ten kinks into one exposure, so the
split takes as many as any one exposure holds (``oblate_tau.
_split_count``): _K_SPLIT, the spherical and oblate count, unless more fall
in one window, up to _K_RING; (k + 1) * n_gl nodes per exposure.
"""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from . import metal as M
from .dtypes import fp64_on_cpu
from .hybrid import combine_cols, get_law
from .oblate_tau import (_K_SPLIT, _contact_kh, _exposure_nodes_kinks, _in_blocks,
                         _large_kinks, _orbit_consts, _sky, _split_count)
from .rings import _check_ring, shape_cols_ring
from .trig import sincos

__all__ = ["ring_kinks", "flux_dev_from_tau_ring"]

_TWO_PI = 2.0 * math.pi
# split points per exposure at most: a nearly edge-on ring's crowd of kinks
# (_split_count; the planet's and both edges' within one exposure)
_K_RING = 12
# Evaluation points (sets x times x exposure nodes) per block of the graph
# (oblate_tau._in_blocks): ~1 GB of fp64 intermediates and cache.
_RING_BLOCK = 1 << 15


# --------------------------------------------------------------------------
# kinks
# --------------------------------------------------------------------------

def _outlines(r, f, ring_in, ring_out, ring_f):
    """The three outlines as oblate ones, (r, f) each stacked (3 n,): the
    planet's own, and a ring edge of radius R the ellipse (R, R (1 -
    ring_f)), of area-equivalent radius R sqrt(1 - ring_f) and flattening
    ring_f."""
    n = max(v.shape[0] for v in (r, f, ring_in, ring_out, ring_f))
    q = mx.sqrt(1.0 - ring_f)
    rs = [r, ring_in * r * q, ring_out * r * q]
    fs = [f, ring_f, ring_f]
    return (mx.concatenate([mx.broadcast_to(v, (n,)) for v in rs]),
            mx.concatenate([mx.broadcast_to(v, (n,)) for v in fs]), n)


def _stack3(v, n):
    """v (n,) or (n, ...), or None: three copies stacked along axis 0."""
    if v is None:
        return None
    if isinstance(v, tuple):
        return tuple(_stack3(c, n) for c in v)
    return mx.concatenate([mx.broadcast_to(v, (n,) + v.shape[1:])] * 3, axis=0)


def _per_set(kk, n):
    """(3 n, m) outline rows -> (n, 3 m) per set, sorted."""
    return mx.sort(mx.concatenate(mx.split(kk, 3, axis=0), axis=-1), axis=-1)


def _ring_kinks(a, b, r, f, theta, ring_in, ring_out, ring_f, k=None, h=None,
                ci=None, consts=None):
    """ring_kinks' work on canonical (n,) inputs: (n, 3 * oblate_tau._N_EVENTS) kink
    phases, sorted, +inf where an outline has fewer. Detached. The three
    outlines are solved as one (3 n,) chain of oblate outlines."""
    sg = mx.stop_gradient
    r3, f3, n = _outlines(*(sg(v) for v in (r, f, ring_in, ring_out, ring_f)))
    a, b, theta = (_stack3(sg(v), n) for v in (a, b, theta))
    if k is None:
        kk = _large_kinks(a, b, r3, f3, theta)
    else:
        if consts is not None:
            consts = _stack3(tuple(sg(c) for c in consts), n)
        kk = _large_kinks(a, b, r3, f3, theta, *(_stack3(sg(v), n) for v in (k, h, ci)),
                          consts=consts)
    return sg(_per_set(kk, n))


def ring_kinks(a, b, r, f, theta, ring_in, ring_out, ring_f, k=None, h=None):
    """The phases (offsets from mid-transit, phi = 2 pi (t - t0) / P) at
    which a ringed planet's light curve has a kink -- an outline tangent to
    the limb -- sorted, +inf in unused slots: shape (n, 24) for n parameter
    sets broadcast from the arguments (Python numbers, numpy or mx arrays).
    a: a/R*; b: impact parameter at conjunction; r, f, theta: the planet;
    ring_in, ring_out, ring_f: the ring; (k, h) = (secosw, sesinw) for an
    eccentric orbit. Float64 on the CPU stream unless every array argument
    is float32."""
    vals = [a, b, r, f, theta, ring_in, ring_out, ring_f] + ([k, h] if k is not None else [])
    arrays = [v for v in vals if isinstance(v, mx.array)]
    dt = (mx.float32 if arrays and all(v.dtype == mx.float32 for v in arrays)
          else mx.float64)
    shape = np.broadcast_shapes(*(tuple(v.shape) if isinstance(v, mx.array)
                                  else np.shape(v) for v in vals))
    n = int(np.prod(shape)) if shape else 1

    def norm(v):
        x = (v.astype(dt) if isinstance(v, mx.array)
             else mx.array(np.asarray(v, dtype=np.float64), dtype=dt))
        return mx.reshape(mx.broadcast_to(x, shape), (n,))

    with mx.stream(mx.cpu):
        cols = [norm(v) for v in vals]
        if k is not None:
            kk, hh = cols[8], cols[9]
            ci = M._ecc_shape(cols[0], cols[1], kk, hh)[2]
            return _ring_kinks(*cols[:8], kk, hh, ci)
        return _ring_kinks(*cols[:8])


# --------------------------------------------------------------------------
# the graph
# --------------------------------------------------------------------------

def _ring_ok(r, f, ring_in, ring_out, ring_f, ring_tau):
    """The parameters' domain as a mask (arrays are never read back:
    traced values outside it give NaN, as the oblate path's do)."""
    return ((f >= 0.0) & (f < 1.0) & (ring_f >= 0.0) & (ring_f < 1.0)
            & (ring_tau >= 0.0) & (ring_out > ring_in)
            & (ring_in * mx.sqrt(1.0 - mx.minimum(mx.maximum(f, 0.0), 0.999999))
               >= 1.0 - 1e-12) & (r > 0.0))


def _graph_kinks(a, b, r, f, theta, ring_in, ring_out, ring_f, k=None,
                 h=None, ew=False):
    """The contact rule's kinks for _tau_graph's canonical (n,) inputs
    (detached: they only place the quadrature's split points)."""
    geo = (a, b, r, f, theta, ring_in, ring_out, ring_f)
    if k is None:
        return _ring_kinks(*geo)
    ci, consts = _orbit_consts(a, b, k, h, ew)
    kc, hc = _contact_kh(k, h, ew)
    return _ring_kinks(*geo, kc, hc, ci, consts=consts)


def _tau_graph(tau, period, a, b, r, f, theta, ring_in, ring_out, ring_f,
               ring_tau, w2d, exp_time, mode, n_gl, n_sub, law, basis=False,
               k=None, h=None, ew=False, kinks=None, k_split=None):
    """oblate_tau._tau_graph for a ringed planet; ``kinks`` the contact
    rule's (_graph_kinks), computed here if not given."""
    law = get_law(law)
    ecc = k is not None
    pars = (period, a, b, r, f, theta, ring_in, ring_out, ring_f, ring_tau) \
        + ((k, h) if ecc else ())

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
        rv, fv, thv, riv, rov, rfv, rtv = cols[3:10]
        X, Y, _, _, front = _sky((_TWO_PI / per) * tt, av, bv, eo)
        far = 2.0 + 2.0 * mx.stop_gradient(rov * rv)          # clear of the outer edge
        X = mx.where(front, X, far)
        Y = mx.where(front, Y, 0.0)
        sth, cth = sincos(thv)
        x0, y0 = X * cth + Y * sth, -X * sth + Y * cth
        return shape_cols_ring(x0, y0, rv, fv, riv, rov, rfv, rtv, law)

    if mode == M._INT_NONE or exp_time == 0.0:
        Bc = inst(tau, 1)
    elif mode == M._INT_SUPER:
        half = 0.5 * exp_time
        off = (np.linspace(-half, half, int(n_sub)) if n_sub > 1
               else np.zeros(1))
        nodes = tau[..., None] + mx.array(off, dtype=tau.dtype)
        Bc = mx.mean(inst(nodes, 2), axis=-2)
    else:
        per1 = mx.stop_gradient(col(1)[0])
        if kinks is None:
            kinks = _graph_kinks(a, b, r, f, theta, ring_in, ring_out, ring_f,
                                 k, h, ew)
        if k_split is None:
            k_split = _split_count(kinks, per1, exp_time, _K_RING)
        T, W = _exposure_nodes_kinks(tau, per1, exp_time, kinks, int(n_gl),
                                     tau.dtype, k_split)
        Bc = mx.sum(inst(T, 2) * W[..., None], axis=-2)
    if basis:
        return Bc
    return combine_cols(Bc, w2d, law)


def _nodes_per_time(exp_time, mode, n_gl, n_sub, k_split=_K_SPLIT):
    """Points the graph evaluates per time (``_tau_graph``'s exposure rule)."""
    if mode == M._INT_NONE or exp_time == 0.0:
        return 1
    if mode == M._INT_SUPER:
        return max(int(n_sub), 1)
    return (int(k_split) + 1) * int(n_gl)


@fp64_on_cpu
def flux_dev_from_tau_ring(tau, period, a, b, r, f, theta, ring_in, ring_out,
                           ring_f, ring_tau, law, u, exp_time, mode, n_gl,
                           n_sub, basis=False, k=None, h=None, ew=False,
                           use_metal=True):
    """``metal.flux_dev_from_tau`` with ``ring_in=`` (that function validates
    the keywords and delegates here). fp32 data on the GPU stream takes the
    ring Metal kernels (``metal_rings``) unless ``use_metal`` is False;
    anything else runs this graph, fp64 on the CPU stream. ``ew``: (k, h)
    hold (e, w [rad]) -- TransitModel's array-ecc route."""
    from .hybrid import large_occultors
    from .metal_hybrid import _canon_w
    from .rings import _large_outlines
    law = get_law(law)
    if tau.ndim not in (1, 2):
        raise ValueError(f"tau must be (m,) or (n, m); got {tau.shape}")
    _check_ring(f, ring_in, ring_out, ring_f, ring_tau)
    # may an outline exceed the star? From the caller's values: below they
    # are arrays, which alone would read as undeclared
    large = _large_outlines(r, f, ring_out)
    squeeze = tau.ndim == 1
    tau2d = tau[None, :] if squeeze else tau
    ecc = k is not None
    params = (period, a, b, r, f, theta, ring_in, ring_out, ring_f, ring_tau) \
        + ((k, h) if ecc else ())
    n_param = max((p.shape[0] if isinstance(p, mx.array) and p.ndim >= 1
                   else 1) for p in params)
    if not basis and isinstance(u, mx.array) and u.ndim == 2:
        n_param = max(n_param, u.shape[0])
    n = max(tau2d.shape[0], n_param)
    pc = [M._canon_param(p, n, tau2d.dtype) for p in params]
    if tau2d.shape[0] != n:
        tau2d = mx.broadcast_to(tau2d, (n, tau2d.shape[1]))
    kh = pc[-2:] if ecc else [None, None]
    w2d = (None if basis else
           _canon_w(u, n, law.n_w, tau2d.dtype, law.name))
    if (use_metal and tau2d.dtype == mx.float32 and M._gpu_stream_active()
            and M.metal_available()):
        from .metal_rings import flux_dev_from_tau_ring_kernel
        out = flux_dev_from_tau_ring_kernel(
            tau2d, *pc[:10], w2d, exp_time, mode, n_gl, n_sub, law,
            basis=basis, k=kh[0], h=kh[1], ew=ew, large=large)
    else:
        # the contact rule's kinks depend on the parameters alone: once per
        # set, not per block
        contact = mode not in (M._INT_NONE, M._INT_SUPER) and exp_time != 0.0
        kinks = (_graph_kinks(*pc[1:9], kh[0], kh[1], ew) if contact
                 else None)
        ks = _split_count(kinks, pc[0], exp_time, _K_RING) if contact else _K_SPLIT

        def run(tt, rows):
            *p10, w, kk, hh, kn = rows
            return _tau_graph(tt, *p10, w, exp_time, mode, n_gl, n_sub, law,
                              basis=basis, k=kk, h=hh, ew=ew, kinks=kn, k_split=ks)
        with large_occultors(large):
            out = _in_blocks(run, tau2d, [*pc[:10], w2d, *kh, kinks],
                             _nodes_per_time(exp_time, mode, n_gl, n_sub, ks),
                             _RING_BLOCK)
    ok = _ring_ok(*pc[3:5], *pc[6:10])[:, None]
    out = mx.where(ok[..., None] if basis else ok, out, mx.nan)
    return out[0] if squeeze and n == 1 else out
