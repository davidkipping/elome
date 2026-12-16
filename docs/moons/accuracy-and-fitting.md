# Accuracy, cost and fitting

## Accuracy

**float64** is exact to rounding with a hybrid law. The test suite
compares every limb-darkening term against an unrelated integration of
the occulted intensity: in polar coordinates about the star's centre,
with the angle each body covers on every circle in closed form, split
at every kink. Against it, Elómë is within $4\times10^{-15}$ of each
term's full-disc flux in every geometry tested:

- the two bodies apart, overlapping and one inside the other, on the
  disc and across the limb;
- the moon off the star while it overlaps the planet on the limb, and
  the planet off the star with the moon on the limb;
- a tiny moon on the planet's edge, and a moon nearly as large as the
  planet;
- either body at the disc's centre, and both off the star;
- exact tangencies: the discs touching from outside and inside, and the
  moon touching the limb while it overlaps the planet.

The sky positions agree with rotation matrices built independently to
$5\times10^{-14}$ of the orbit's size. They agree with LUNA's equations
(Kipping 2011), after converting the elements, to $10^{-11}$. Light
curves on circular and eccentric orbits agree to $10^{-13}$ with the
photometry evaluated at those independent positions, and a moon of zero
size and mass leaves the planet's own light curve to $2\times10^{-14}$.

**The quadratic law** (and the uniform and linear laws, its special
cases) is exact for each body's disc. Where the two discs overlap on the
star, its $\mu^1$ term would need incomplete elliptic integrals. Elómë
instead takes the overlap's exact $\mu^0$, $\mu^2$ and $\mu^4$ moments
and closes the $\mu^1$ term with a distribution of $\mu^2$ that matches
their mean and variance. For a moon of radius 0.03 on a planet of 0.1,
that is within $1.3\times10^{-9}$ while the overlap is on the disc, and
$7.6\times10^{-7}$ at worst while it straddles the limb. Treating the
moon's whole disc at one intensity would be off by about $10^{-5}$
there. The error grows with the overlap's size: for a moon of 0.1 on a
planet of 0.3 it reaches $1.5\times10^{-5}$ across the limb, and for a
moon as large as its planet (`moon_r = 1`, both 0.1) $1.1\times10^{-5}$.
Where one
disc lies wholly inside the other, the overlap is the smaller disc's own
part on the star, whose $\mu^1$ term is exact, and so is the light
curve; as the overlap nears that, the closure gives way to the exact
term less a closure on the shrinking remainder.

**float32** keeps the moon's phase to its float32 rounding however far
the data lie from `t0`. The barycentre's orbit numbers and residual
times, and the moon's phase at each transit, are reduced in float64 on
the host, as on the anvil path. 120 orbits from a BJD-sized `t0`, a
light curve with a hybrid law is within $3\times10^{-8}$ of float64, and
with the quadratic law within $2\times10^{-7}$, the quadratic disc's own
float32 level.

### Where float32 has limits

- **The quadratic law where the discs overlap across the limb.** There
  the $\mu^1$ term goes as the square root of $\mu^2$, so the closure
  magnifies any rounding in the overlap's moments. Elómë keeps that
  rounding at the overlap's own scale, about $10^{-8}$, by taking Green's
  integrals about a point near the overlap rather than about the star's
  centre (see {doc}`../reference/how-it-works`). While the overlap
  straddles the limb, a float32 quadratic light curve is within
  $6\times10^{-7}$ of float64 (the median is $10^{-8}$). A hybrid law is
  within $1.5\times10^{-8}$ there.
- **`t0`** is the least precise gradient, as for every model, since the
  float32 times are.

Gradients in every parameter, the moon's included, agree with finite
differences, under the contact rule as well (see {doc}`light-curves`).

## Cost

A model with a moon is called eagerly, not under `mx.compile`. The host
chooses which points either body can reach the star from and where the
two discs overlap, so each call pays a fixed cost for building the
graph, and then a few operations per point that is evaluated. In float32
on the GPU each disc and the overlap are fused Metal kernels, which
makes a fit about three times faster than the same graph would be. Points far from transit
cost nothing. The overlap is computed only where the discs overlap on
the star, and mutual events are brief. Under the contact rule each
exposure also pays for its event search, and for one piece of `n_gl`
nodes per stretch between its kinks: most exposures have none, and so
one piece. The search carries no gradient, and in float32 on the GPU it
runs compiled. Batch parameter sets with `light_curves` or the anvil
model rather than calling `light_curve` in a loop. Spherical, oblate, ringed and spotted models
never load or run any of the moon code.

## Fitting a moon

- **Restrict the node to 180°.** The mirror image (`moon_node`,
  `moon_w` and `moon_phase` each plus 180°) gives the same light curve,
  so every posterior has two copies of each mode. A range such as
  $(-90°, 90°)$ keeps a coplanar moon (node 0) in the middle and leaves
  out its mirror. For an edge-on planet the mirror of a prograde moon is
  a retrograde one: the transit cannot tell them apart.
- **Sample the orientation isotropically.** An orbit normal uniform on
  the sphere has $\cos$(`moon_inc`) uniform on $[-1, 1]$ and the node
  uniform.
- **Expect the period to alias.** The light curve samples the moon's
  phase only around each transit, so periods that bring the moon back to
  nearly the same phases at the observed transits fit nearly as well: a
  comb of narrow modes about $P_m^2/P$ apart. Bound the period, or, with
  a gradient-free sampler, sample it in vernier coordinates (below).
- **The mass and the radius are separate signals.** `moon_q` moves the
  planet about the barycentre, which shifts its transits in time and
  duration; `moon_r` adds the moon's own dip. A moon of zero mass makes
  no timing signal, and one of zero radius makes no dip.
- **Keep chains physical.** The model returns a finite light curve for a
  moon that dips inside the planet's disc (an eccentric orbit with
  `moon_a` $(1 - e_m) \le 1 +$ `moon_r`), and it knows nothing of
  stability. A moon must orbit well inside the planet's Hill radius,
  $a\,(M_p / 3M_\star)^{1/3}$ in stellar radii; on a prograde orbit,
  within about half of it (Domingos, Winter & Yokoyama 2006). Bound
  `moon_a` or add these as priors.
- **Prefer a hybrid law** where the overlap's limb darkening matters:
  it is exact there, while the quadratic law's closure is good to
  $7.6\times10^{-7}$ in float64 and $6\times10^{-7}$ in float32 (see
  above).
- **Batch the chains.** `elome.anvil.make_moon_transit_flux` evaluates
  every chain in one call, with gradients. Call it eagerly, not under
  `mx.compile`.
- **With anvil**, `make_transit_target(..., moon=True,
  moon_period_guess=P_m)` builds the whole problem, for the quadratic law
  or a hybrid law. The moon is sampled as `moon_r` and `moon_a` (planet
  radii), `moon_p_off` (days, the period's offset from
  `moon_period_guess`), `moon_q`, `cos_moon_inc`, `moon_node` and
  `moon_phase` (degrees). With `moon_eccentric=True` it adds
  `moon_secosw` and `moon_sesinw`. The boxes are
  `elome.anvil.DEFAULT_BOUNDS`. Its node box is $(-90°, 90°)$, and
  `moon_p_off` has no default, so pass `bounds={"moon_p_off": (lo,
  hi)}`. `tt.model_params(t0, period, moon_per=...)` converts a period
  to its offset, and `tt.moon_periods(draws)` gives the periods of
  model-space draws. Run the sampler with `compile_step=tt.compile_step`.

## The period in vernier coordinates

```{warning}
For **gradient-free samplers only**: anvil's ensemble sampler, its SMC
and flow mode, or a nested sampler. The target is marked
`supports_grad=False`, and anvil's ChEES-HMC refuses it.
```

`make_transit_target(..., moon_period_coords="vernier")` samples the
moon's period in the **vernier coordinates** of Hippke & Heller (2026,
[arXiv:2612.24953](https://arxiv.org/abs/2612.24953)). The number of moon
orbits per planet orbit is split into a whole number and a fraction:

$$
\frac{P}{P_m} = n + r + c,
$$

where $n$ is `moon_orbits` rounded down and $r$ = `moon_advance`, in
$[0, 1)$, is how far the moon's phase advances, in turns, from one transit
to the next. At transit $E$ the moon's phase is `moon_phase` $+ E r$
(mod 1), whatever $n$ is. The aliases differ only in $n$, so they become
neighbouring plateaus of nearly equal likelihood, which a sampler crosses
freely, instead of narrow modes separated by deep valleys. `moon_phase` is
already the phase at the reference transit, the one nearest the data's
middle, so only `moon_p_off` changes: it is replaced, in its place in the
vector, by `moon_advance` and `moon_orbits`.

- **The constant $c$** $= \mathrm{frac}(P_\mathrm{ref}/P_{m,\mathrm{ref}}) -
  1/2$ puts the guessed period (`moon_period_guess`) at $r = 1/2$. The two
  ends of $r$'s box, which are the same phase advance, then lie opposite
  the guess. Without the shift, a moon whose period is close to a whole
  fraction of the planet's would sit on that seam, split between $r
  \approx 0$ and $r \approx 1$, and the sampler stalls there.
- **The prior stays uniform in the moon's period.** The target adds
  $\log |\partial P_m / \partial r| = \log P - 2 \log (P/P_m)$ to the
  likelihood, so the posterior is the one `moon_p_off` would give over the
  same box.
- **The box is whole plateaus:** $P_m$ from $P / (n_\mathrm{hi} + 1 + c)$
  to $P / (n_\mathrm{lo} + c)$, which `tt.moon_period_box` gives. Pass
  `bounds={"moon_orbits": (n_lo, n_hi)}`, whole numbers;
  `elome.anvil.vernier_moon_period` gives them from a range of periods.
  The box reaches at most one alias spacing beyond that range at each
  end. `moon_advance`'s box is fixed at $[0, 1)$, and
  `make_transit_target` refuses a narrower one: it would cut the period's
  prior into separate intervals, one per plateau.
- **Why gradient-free.** Rounding $n$ down makes the likelihood piecewise
  constant in `moon_orbits`, with a step between plateaus. A gradient sees
  neither the plateaus nor the steps. Measured on the case below, ChEES
  chains do cross plateaus but never converge (R-hat 2 to 3.4): the steps
  shrink its step size until it cannot cross the broad directions within
  each alias. In a single alias the same sampler mixes well.

```python
from elome.anvil import make_transit_target, vernier_moon_period

n_box = vernier_moon_period(period_guess, moon_period_guess, 0.6, 1.2)  # days
tt = make_transit_target(t, y, yerr, t0_guess, period_guess, moon=True,
                         moon_period_guess=moon_period_guess,
                         moon_period_coords="vernier",
                         bounds={"moon_orbits": n_box})
# ... sample tt.target with anvil's ensemble sampler, then:
moon_per = tt.moon_periods(tt.transform.model_np(chain))
```

Measured on a synthetic planet ($P$ = 30 d) with a 0.9-day moon, three
transits at 10-minute cadence and moon periods from 0.59 to 1.21 days:
26 aliases. 512 walkers started spread across every alias, with stretch
moves only, on one machine:

| period sampled as | iterations | time | worst R-hat | R-hat of $P_m$ | alias switches per walker |
|---|---|---|---|---|---|
| `moon_p_off` | 100,000 | 623 s | 2.07 | 2.07 | 49 |
| vernier | 40,000 | 254 s | 1.21 | 1.08 | 2,040 |
| vernier, anvil flow mode | 10,000 | 85 s, after 386 s of training | 1.05 | 1.05 | 933 |

Both vernier runs put the same weight on each alias as an independent SMC
run (total variation 0.02 and 0.014). The comb that `moon_p_off` presents
also defeats anvil's flow mode, whose importance efficiency on it is below
0.001; on vernier coordinates the flow fits the posterior (importance
efficiency 0.36), and sampling in its coordinates is the fastest route
here.

### Which sampler

**Recommended: anvil's flow mode.** Train a flow on the vernier target,
then run the ensemble sampler in the flow's coordinates. Read the flow's
report before sampling: it warns when the fit is poor.

```python
import anvil
from anvil.kernels.ensemble import EnsembleKernel, StretchMove

flow = anvil.flow.train(tt.target, compile_step=False)
print(flow.report)
ft = flow.wrap(tt.target)
res = anvil.run(EnsembleKernel(ft, moves=[(StretchMove(), 1.0)]), ft,
                flow.start(512), n_warmup=500, n_samples=2000, thin=5,
                compile_step=False)
moon_per = tt.moon_periods(tt.transform.model_np(res.get_chain(flat=True)))
```

`res.get_chain()` returns draws in the target's own coordinates, as a
plain run does.

- **Without a flow,** for a short fit where training is not worth its
  minutes, run the ensemble sampler directly with stretch and
  differential-evolution moves mixed half and half,
  `moves=[(StretchMove(), 0.5), (DEMove(), 0.5)]`. On the case above it
  reached R-hat 1.14 and 2,600 effective samples after 40,000
  iterations, against 1.21 and 1,800 with stretch moves alone. The slow directions are the planet's $b$, $a$ and
  $r$, not the aliases.
- **For the evidence,** anvil's SMC puts the right weight on each alias,
  but its $\ln Z$ differed by about one nat between seeds on this case.
  Compare models with several seeds, or with a nested sampler.
- **Not ChEES-HMC,** nor any other gradient-based sampler (see the
  warning above).
