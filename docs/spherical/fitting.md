# Fitting a spherical planet

This page is about sampling a posterior: which entry point to use, how to
call it from each kind of sampler, and the mistakes that produce a wrong
answer without any error. Before writing a sampler loop, read
{doc}`../guides/batching`. It is the one rule that decides whether
Elómë is the fastest code you have or the slowest.

## The model a sampler sees

`elome.anvil` provides ready-made models in the contract samplers want:
`model_fn(v, x)` maps a `(n_chains, n_params)` array of parameters and
the data's times to a `(n_chains, m)` array of flux deviations, in one
fused Metal kernel, with analytic gradients.

| builder | parameters, in order |
|---|---|
| `make_quad_transit_flux(period_ref)` | `t0_off, p_off, r, b, a, q1, q2, df0` (8, circular) |
| `make_ecc_transit_flux(period_ref)` | `t0_off, p_off, r, b, a, q1, q2, secosw, sesinw, df0` (10, eccentric) |
| `make_hybrid_transit_flux(period_ref, limb_dark=...)` | a hybrid law, optionally eccentric, spotted, and with exposures |
| `make_eclipse_flux(period_ref, transittype=...)` | a secondary eclipse, or a transit and an eclipse together ({doc}`../guides/sampler-api`) |

`elome.anvil.transit_param_names(...)` gives the parameter order for any
combination of the last two builders' options.

The order is `elome.anvil.PARAM_NAMES` and `PARAM_NAMES_ECC`: in the
eccentric model `secosw` and `sesinw` come *before* `df0`.

- `t0_off` and `p_off` are offsets from a reference epoch and period, so
  that float32 carries small numbers.
- `q1` and `q2` are the Kipping (2013) limb-darkening parameters (uniform
  on $[0, 1]^2$ for physical quadratic profiles).
- `df0` is a flux offset.
- The eccentric model samples $(\sqrt{e}\cos\omega, \sqrt{e}\sin\omega)$,
  and `b` is the impact parameter at inferior conjunction,
  $\cos i = b\,(1 + e\sin\omega) / [a\,(1 - e^2)]$.

Both models run on the same kernel. A circular orbit is the case $e = 0$
of the eccentric one, and chains at $e = 0$ skip the Kepler solve.

## Fitting real mission data with anvil

`make_transit_target` builds the whole fitting problem from a light
curve: model, likelihood, parameter boxes and reporting:

```python
import numpy as np
import mlx.core as mx
from elome.anvil import make_transit_target, import_engine
from elome.ld import u_to_q_np
engine, _ = import_engine()

tt = make_transit_target(t, y, yerr,          # BJD/BTJD/BKJD; flux near 1
                         t0_guess=t0_guess, period_guess=period_guess)

# starting points: a physical guess, mapped into the sampler's space, jittered
q1, q2 = u_to_q_np(0.4, 0.25)
v0 = tt.model_params(t0=t0_guess, period=period_guess, r=0.1, b=0.3, a=9.0,
                     q1=float(q1), q2=float(q2))
u_start = tt.transform.from_model_np(v0)
rng = np.random.default_rng(1)
u0 = mx.array((u_start + 1e-3 * rng.standard_normal((1024, u_start.size)))
              .astype(np.float32))           # (n_chains, 8)

res = engine.run(engine.ChEESHMC(tt.target, max_leapfrog=384),
                 tt.target, u0, n_warmup=300, n_samples=200)

# the samples, back in physical units and the input time system
phys = tt.transform.to_physical(
    tt.transform.model_np(res.get_chain(flat=True).astype(np.float64)))
for name, col in zip(tt.param_names, phys.T):
    print(f"{name:>7s} = {col.mean():.8g} +/- {col.std():.2g}")
```

It owns the conditioning that the float32 path depends on, so that you
never have to rediscover it:

- the float64 reduction and epoch centring of the times (a raw BJD has a
  0.25-day float32 resolution and cannot survive otherwise);
- fitting $y - 1$, so the model carries numbers of the size of the
  transit depth;
- the parameter boxes (`elome.anvil.DEFAULT_BOUNDS`, overridable with
  `bounds=`) and any priors on them (anvil `Prior` objects, `priors=`);
- reporting values back on the input time system;
- with `eccentric=True`, the joint-constraint barrier described below.

The default quadratic target is instantaneous: it does not integrate over
exposures, and `exp_time=` raises. For long-cadence data, which an
instantaneous model fits with a bias (see {doc}`../guides/exposures`),
use a hybrid law with `exp_time=` (next section).

`tt.model_params(t0=..., period=..., r=..., ...)` converts physical values
into the model's parameter vector. `tt.x64`, `tt.y_fit` and `tt.model_fn`
are exposed so that a different likelihood, such as a Gaussian process
over the same mean model, can wrap them. `tt.model_fn` takes the sampled
vector, in either coordinates (below); such a likelihood adds
`tt.coords_log_density(v)`, which is 0 in native coordinates. `examples/fit_mission_data.py`
in the repository runs the whole thing end to end, and the first
tutorial does it step by step.

### Hybrid limb darkening and spotted stars

`limb_dark="hybrid2" | "hybrid4" | "hybrid5"` fits a hybrid law instead
of the quadratic one. Its weights are sampled through the law's own q
prior (`q1` to `qn`, uniform on the cube and mapped onto exactly the
physical profiles; see {doc}`../reference/hybrid-laws`), and `exp_time=`
integrates each exposure, by the contact rule by default:

```python
tt = make_transit_target(t, y, yerr, t0_guess=..., period_guess=...,
                         limb_dark="hybrid4", exp_time=29.4 / 1440)
```

`n_spots=K` (a hybrid law only) adds a spotted star: four parameters per
spot and three for the star's rotation (see {doc}`../spots/accuracy-and-fitting`).
`elome.anvil.transit_param_names` gives the vector's order for any
combination of options, and `tt.param_names` the target's own. A spotted
model is evaluated eagerly, so pass `compile_step=tt.compile_step` (False)
to `engine.run`:

```python
tt = make_transit_target(t, y, yerr, t0_guess=..., period_guess=...,
                         limb_dark="hybrid4", n_spots=2,
                         bounds={"prot": (8.0, 14.0)})
res = engine.run(engine.ChEESHMC(tt.target, max_leapfrog=128), tt.target,
                 u0, n_warmup=300, n_samples=200,
                 compile_step=tt.compile_step)
```

### Secondary eclipses

`transittype="secondary"` fits a secondary eclipse alone, and
`transittype="both"` a transit and an eclipse that share one orbit. Either
adds the planet's flux ratio `fp` (box `(0, 0.01)` by default), and `y` is
the light of the star and planet together, normalised to 1 outside any
event. An eclipse alone has no limb darkening, so its vector has no `q`.
The model is `make_eclipse_flux` (see {doc}`../guides/sampler-api`):

```python
tt = make_transit_target(t, y, yerr, t0_guess=..., period_guess=...,
                         transittype="both", eccentric=True, rstar=1.1)
```

- **The timed event.** `timing="transit"` (the default) samples the
  mid-transit time, `t0_off`, and places the occultation from the period,
  $e$ and $\omega$. `timing="occultation"` samples the mid-occultation
  time, `tocc_off`, with `t0_guess` and `tt.model_params(t0=...)` then a
  mid-occultation time, and places the transit the other way. They are
  one model in two coordinates.
- **The orbit.** Circular by default, sampled with `eccentric=True`, or
  fixed with `ecc=` and `w=` (degrees). $e$ and $\omega$ set the eclipse's
  duration as well as its time. The barrier below is attached to a fixed
  eccentric orbit too.
- **Light travel.** `rstar=` (the star's radius in solar radii) adds the
  light-travel time across the orbit to the occultation, about $2a/c$:
  tens of seconds for a hot Jupiter. Without it the eclipse is at the
  geometric conjunction, as in `TransitModel`.
- **Exposures.** `exp_time=` integrates the transit and the eclipse by
  one rule, `integration`: the contact rule (the default, `n_gl`) splits
  the eclipse at its own contacts; `"supersample"` takes `n_sub` nodes.

Eclipses are for a spherical planet on an unspotted star.

### The eccentric model needs a barrier

Two physical constraints couple parameters: the orbit must clear the
star at periastron, $a(1-e) > 1 + r$, and the inclination must be real,
$|\cos i| \le 1$. No box on single parameters can express them. And
because Elómë keeps every computation finite, an unphysical geometry
returns an ordinary finite log-likelihood, so a chain can sample an
improper posterior without any error.

`make_transit_target(..., eccentric=True)` and `make_ecc_target` attach
a smooth quadratic barrier for you. A hard `-inf` wall would make HMC
diverge. With your own likelihood, add `ecc_constraint_penalty` or wrap
the likelihood in `PenalizedLogLike`. **Omitting the barrier is the
easiest way to get a wrong eccentric fit.**

## Fathom coordinates for ensemble samplers

```{note}
Built for **ensemble samplers** (anvil's ensemble sampler, its flow mode,
emcee). With HMC, sample the native parameters: the map is only once
differentiable where the chord touches the limb from inside ($b = 1 - r$),
and the box on $r$ becomes a curved wall in these coordinates, both of
which trouble a gradient sampler near grazing.
```

In $(r, b, a)$ a transit's posterior is curved: the depth trades against
$r$, $b$ and the limb darkening, and the duration against $b$ and $a$.
`make_transit_target(..., coords="fathom")` samples instead what the light
curve measures most directly, in the places of `r`, `b` and `a`:

- **`log_depth`**, $\ln X$ with $X = A\,I(\mu)/\langle I\rangle$: the
  planet's occulted area at mid-transit, $A$ ($= r^2$ unless the transit
  grazes), times the limb darkening under the planet's centre over the
  disc's mean. $X$ is close to the mid-transit depth.
- **`zeta`**, which places the chord: $\beta = \exp(-e^{-\zeta})$ is
  $b/(1 + r)$ for a transit that does not graze, and continues through a
  grazing one to 1 at external tangency. $b \to 0$ is a light
  tail at $\zeta \to -\infty$, not a wall.
- **`log_t14`**, $\ln T_{14}$ (days), the first-to-fourth-contact
  duration, which sets $a$.

**The prior stays exact.** The target adds
$\ln|\det \partial(r, b, \ln\rho_\star)/\partial(\ln X, \zeta, \ln T_{14})|$
and imposes the boxes on $r$, $b$ and $\ln\rho_\star$ at the mapped values,
so the prior is uniform in $r$, $b$ and $\ln\rho_\star$ ($\rho_\star$ in
kg m$^{-3}$, from Kepler's third law). That differs from the native
target, which is uniform in $a$; give the native target
`priors={"a": anvil.LogUniform()}` for the same prior density. Other priors go in
`priors=`, on $r$, $b$ or `log_rho`, evaluated at the mapped values:

```python
import numpy as np
import anvil
from anvil.kernels.ensemble import EnsembleKernel
from elome.anvil import make_transit_target

tt = make_transit_target(t, y, yerr, t0_guess, period_guess,
                         limb_dark="hybrid2", coords="fathom",
                         bounds={"log_rho": (5.0, 9.5)},        # ln rho*, kg m^-3
                         priors={"log_rho": anvil.Gaussian(7.25, 0.3)})
v0 = tt.model_params(t0=t0_guess, period=period_guess, r=0.1, b=0.3, a=9.0,
                     q1=0.4, q2=0.3)                  # physical values, mapped
u_start = tt.transform.from_model_np(v0)
# ... jitter u_start into a (512, d) ball u0, as above, then:
res = anvil.run(EnsembleKernel(tt.target), tt.target, u0,
                n_warmup=1000, n_samples=3000, thin=3)
phys = tt.physical(tt.transform.model_np(
    np.asarray(res.get_chain(flat=True), dtype=np.float64)))
print(phys["r"].mean(), phys["b"].mean(), phys["a"].mean(), phys["log_rho"].mean())
```

`tt.physical` returns every sampled parameter by name together with `t0`,
`period`, `r`, `b`, `a` and `log_rho`, for either coordinates.

What to know:

- **Circular orbits only**, a primary transit of an unspotted star without
  a moon, and $r < 1$. `make_transit_target` refuses anything else.
- **Only transits.** A chord that misses the star, $b > 1 + r$, has no
  fathom point, where the native box ($b$ up to 1.2) holds some. For a
  detected transit no posterior mass lies there. $b = 0$ itself lies at
  $\zeta = -\infty$: start a little away from it.
- **The coordinates have no box of their own**: bound $r$, $b$ and
  `log_rho` (or `a`, converted at `period_guess`). The target's prior is
  then improper in anvil's eyes, so anvil's SMC and its evidence refuse
  it (use the native target for an evidence), and a flow cannot be
  trained from prior draws. Train it on draws from a short run instead:

  ```python
  pilot = anvil.run(EnsembleKernel(tt.target), tt.target, u0,
                    n_warmup=500, n_samples=1000, thin=5)
  flow = anvil.flow.train(tt.target, draws=np.asarray(pilot.get_chain(flat=True)))
  print(flow.report)
  ft = flow.wrap(tt.target)
  res = anvil.run(EnsembleKernel(ft), ft, flow.start(512),
                  n_warmup=200, n_samples=3000, thin=3)
  ```
- **Your own likelihood.** `elome.fathom_to_physical(log_depth, zeta,
  log_t14, period, q, limb_dark)` returns $(r, b, a, \ln\rho_\star)$ and
  the log-Jacobian, for MLX arrays (differentiable, either precision) or
  numpy; `elome.physical_to_fathom` is the inverse. The log posterior is
  your log-likelihood at $(r, b, a)$, plus your log-prior on
  $(r, b, \ln\rho_\star)$, plus the log-Jacobian. For a prior uniform in
  $a$ instead, add $\ln(a/3)$. The log-Jacobian is $-\infty$ where a
  point has no geometry, $r \geq 1$ included. To wrap the target's own
  model instead (a Gaussian process, say), `tt.model_fn(v, x)` takes the
  fathom vector and `tt.coords_log_density(v)` returns the log-Jacobian
  plus the priors on $r$, $b$ and $\ln\rho_\star$, $-\infty$ outside their
  boxes: add it to your log-likelihood.
- **Priors on $r$, $b$ and `log_rho`** are applied inside the likelihood,
  so `tt.transform.priors` and anvil's run record do not list them; they
  are kept in `tt.fathom_priors`.

### What to expect

Measured on a TESS-like sector (27 days at 2-minute cadence, 500 ppm per
point) of a planet with $r = 0.1$, $a = 10$ and $P = 3.5$ days under the
hybrid2 law, with the same prior in every run. The ensemble sampler ran
512 walkers with stretch and differential-evolution moves, from one ball
of physical parameters about the truth, 1,000 warmup and 9,000 sampling
iterations, two seeds. The flows were trained (`anvil.flow.train`'s
defaults) on draws from a 5,500-iteration pilot run in the same
coordinates, then sampled for 9,000 iterations; their fixed cost is the
pilot and the training
([`benchmarks/bench_fathom.py`](https://github.com/davidkipping/elome/blob/main/benchmarks/bench_fathom.py)).
ESS is of the slowest physical parameter.

$b = 0.5$:

| sampled | ESS/s | fixed cost | time to 1,000 ESS | worst $\hat R$ |
|---|---|---|---|---|
| native | 469–590 | 1 s | 3 s | 1.056 |
| fathom | 499–658 | 1–2 s | 3 s | 1.048 |
| native + flow | 5,860–5,930 | 46–48 s | 46–48 s | 1.004 |
| fathom + flow | 5,470–5,580 | 50–52 s | 50–52 s | 1.004 |

$b = 0.9$, where the chord touches the limb from inside ($b = 1 - r$):

| sampled | ESS/s | fixed cost | time to 1,000 ESS | worst $\hat R$ |
|---|---|---|---|---|
| native | 253–305 | 1–2 s | 5–6 s | 1.124 |
| fathom | 284–330 | 1–2 s | 5 s | 1.089 |
| native + flow | 2,460–5,650 | 47–48 s | 47–49 s | 1.008 |
| fathom + flow | 1,920–5,470 | 50 s | 50 s | 1.010 |

$b = 0.5$, fitted as a tidally locked ellipsoid ({doc}`../oblate/tidal`),
with the fluid Love number $h_f$ sampled in $(0, 2)$ at a mass ratio of
$10^{-3}$ (the data were made by a sphere; at $a = 10$ they leave $h_f$
unconstrained):

| sampled | ESS/s | fixed cost | time to 1,000 ESS | worst $\hat R$ |
|---|---|---|---|---|
| native | 36–37 | 17–18 s | 44–46 s | 1.056 |
| fathom | 47–52 | 17 s | 36–38 s | 1.043 |
| native + flow | 638–642 | 214–215 s | 215–216 s | 1.005 |
| fathom + flow | 630–634 | 216–220 s | 217–221 s | 1.005 |

- **Fathom coordinates mix the geometry 1.4 to 2.5 times faster**: the
  effective samples of $r$, $b$ and $\ln\rho_\star$ per run rose 1.4,
  1.6 and 2.2 times at $b = 0.5$, 1.9, 1.7 and 2.2 times at $b = 0.9$,
  and 1.6, 1.8 and 2.5 times in the tidal fit. The limb darkening's `q1`,
  which they leave as it is, then limits the run, so the slowest
  parameter gains less: about 1.1 times in ESS per second for the sphere
  (0.93 to 1.31 between seeds) and 1.3 to 1.4 times for the tidal fit, where
  the map's cost is negligible. $\hat R$ was lower in every case.
- **The map costs a fixed 0.1–0.2 ms per iteration** of 512 walkers:
  13–18% of a spherical iteration on this light curve, under 1% of a
  tidal one.
- **A flow decorrelates the draws** almost completely, 10 to 20 times the
  plain ensemble's rate, after a fixed cost of about 50 seconds here
  (spherical) or 3.5 minutes (tidal). It pays beyond roughly 10,000 to
  30,000 effective samples on these cases, or when the plain sampler
  does not converge. On top of a flow, fathom coordinates add nothing: the flow
  removes the curvature either way. At $b = 0.9$ one run of each pair
  mixed less well, at 1,900–2,500 ESS/s against about 5,500; one of the
  two had a poorly fitted flow (importance efficiency 0.25, against
  0.91–0.97 for the others).

## anvil's emcee-style sampler

For an emcee-style workflow on the GPU, `anvil.EnsembleSampler` has the
same `(nwalkers, ndim, log_prob_fn)`, `run_mcmc` and `get_chain` surface
as emcee. The stretch move runs entirely on the GPU, with no upload or
synchronisation inside the loop. Its `log_prob_fn` must take and
return MLX arrays, `(nwalkers, ndim) -> (nwalkers,)`. Pair it with
`ChunkedGaussianLogLike` as `elome.anvil.make_target` does.

## emcee on the CPU

emcee can batch through `vectorize=True`, but know what it batches. The
default stretch move updates the ensemble in two halves, so your
log-probability receives `(n_walkers/2, ndim)`. That is two dispatches
per move, each carrying `n_walkers/2 × m` points. Size the ensemble so
that a *half*-ensemble dispatch carries at least $3\times10^4$ points.

A correct and fast recipe, priors included:

```python
import numpy as np, mlx.core as mx, emcee
from anvil.precision import ChunkedGaussianLogLike
from elome.anvil import make_quad_transit_flux
from elome.orbit import epoch_center_times

model = make_quad_transit_flux(period_ref)        # fused Metal kernel inside
x64 = epoch_center_times(t, t0_ref, period_ref)   # float64 host preprocessing
loglike = ChunkedGaussianLogLike(model, x64, y - 1.0, yerr)  # fp32-safe sums
loglike_c = mx.compile(lambda v: loglike(v))      # ~1.5x: fuses the reduction

lo = np.array([-0.5, -0.05, 0.01, 0.0, 2.0, 0.0, 0.0, -0.01])
hi = np.array([ 0.5,  0.05, 0.50, 0.9, 50., 1.0, 1.0,  0.01])

def log_prob_batch(theta):                        # (n_walkers/2, 8) from emcee
    lp = np.array(loglike_c(mx.array(theta.astype(np.float32))),
                  dtype=np.float64)
    bad = np.any((theta < lo) | (theta > hi), axis=1)
    lp[bad] = -np.inf                             # emcee treats -inf as reject
    return lp

sampler = emcee.EnsembleSampler(n_walkers, 8, log_prob_batch, vectorize=True)
```

Three things this recipe gets right that a minimal one gets wrong without
any error:

1. **Priors are mandatory.** Unphysical proposals (negative `r`, `q1`
   outside $[0, 1]$, $|b| > a$) return ordinary finite log-likelihoods.
   Without the bounds the chain wanders into flat, unbounded directions
   and mirror modes, and samples an improper posterior. anvil's parameter
   transforms impose such bounds for you; emcee does not.
2. **Compile the likelihood.** `mx.compile` fuses the reduction. The same
   likelihood run eagerly is about 1.5 times as slow at 1024 × 65,536
   points (29.3 against 19.7 ms, [`benchmarks/bench_vjp.py`](https://github.com/davidkipping/elome/blob/main/benchmarks/bench_vjp.py)).
3. **Use `ChunkedGaussianLogLike`, not a bare `mx.sum`.** A single
   float32 sum over a long light curve accumulates rounding towards the
   scale of a Metropolis decision. The chunked tree (16,384-point chunks
   by default) keeps it small. Casting the finished float32 sum to float64
   recovers nothing.

## Your own sampler

The principle is the same: propose for all chains, stack the proposals
into `(n_chains, ndim)`, make one likelihood call, and accept or reject
in a vectorised step. Extra chains are nearly free while the GPU is
unsaturated, below about $10^6$ points per dispatch. Beyond that, the
time grows linearly with the number of chains.

## Tuning HMC

### Measure the trajectory length

ChEES-HMC adapts its step size but is given a ceiling on the trajectory
length, `max_leapfrog`. That ceiling matters a great deal, and in
opposite directions on the two models. With 256 chains, 300 warmup and
200 samples on 20,000 points ([`benchmarks/bench_leapfrog_cap.py`](https://github.com/davidkipping/elome/blob/main/benchmarks/bench_leapfrog_cap.py)):

| `max_leapfrog` | circular, 8 parameters | eccentric, 10 parameters |
|---:|---|---|
| 16 | 7.7 ESS/s, $\hat R$ 2.20 | **5.3 ESS/s**, $\hat R$ 3.91 |
| 24 | 8.2 ESS/s, $\hat R$ 1.83 | 4.9 ESS/s, $\hat R$ 3.74 |
| 96 | 10.9 ESS/s, $\hat R$ 1.13 | 2.0 ESS/s, $\hat R$ 3.78, 172 divergences |
| 384 | **71.2 ESS/s**, $\hat R$ **1.00** | — |

On the well-conditioned circular posterior, going from 24 to 384 buys
8.7 times the effective samples per second and takes $\hat R$ from 1.83
to 1.00, with no divergences. On the eccentric posterior the same change
is harmful: the sampling rate falls steadily and long trajectories
eventually break the integrator. Its duration ridge in $(a, b, e, \omega)$
is not traversed by going further in a straight line. The robust claim
is the direction and size of the effect, not the number 384. Re-measure
for your problem: it is two lines of configuration.

### What to expect from the eccentric model

From the reference run (`examples/chees_ecc.py`, measured by
[`benchmarks/ecc_sampling_geometry.py`](https://github.com/davidkipping/elome/blob/main/benchmarks/ecc_sampling_geometry.py)):

1. **Give it a long warmup.** ChEES produced about 1% divergences after
   200 warmup iterations and none after 400–600. They come from the
   step-size adaptation, not from the constraint barrier: removing the
   barrier leaves the divergence count unchanged, and it is active in
   none of the samples.
2. **Budget for slow mixing.** Transit photometry constrains a
   *combination* of $(a, b, e, \omega)$ through the transit duration, so
   the posterior is a curved, strongly correlated ridge that a diagonal
   mass matrix crawls along. At 256 chains × (400 warmup + 400 samples)
   the circular problem reaches $\hat R = 1.46$ and the eccentric one
   3.53, improving from 5.54 at 100 samples. That is slow mixing, not a
   trap: the truth is recovered within 1σ on all ten parameters.

## Gradients cost nothing until you use them

MLX computes a gradient only when a sampler asks for one, with `mx.grad`
or `mx.vjp`, and Elómë's gradient kernels recompute what they need rather
than storing a tape. So a forward-only sampler (Metropolis, the stretch
move, emcee) pays only for the forward kernel: 19.6 ms at 1024 chains ×
65,536 points on a circular orbit. A gradient sampler such as ChEES-HMC
pays 54.4 ms for the value and gradient together. That is under three
times a forward evaluation, and about 570 times cheaper than reverse-mode
automatic differentiation of the same model (see
{doc}`../reference/performance`).
