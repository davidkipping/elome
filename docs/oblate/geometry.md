# Geometry

```{image} ../assets/oblate_geometry_light.svg
:alt: An elliptical planet crossing a limb-darkened star, with its semi-axes A and B, the long axis at angle theta from the direction of motion, and the impact parameter b.
:class: only-light
:width: 560px
:align: center
```

```{image} ../assets/oblate_geometry_dark.svg
:alt: An elliptical planet crossing a limb-darkened star, with its semi-axes A and B, the long axis at angle theta from the direction of motion, and the impact parameter b.
:class: only-dark
:width: 560px
:align: center
```

## The parameters

The planet's projection is an ellipse with semi-axes $A \ge B$ (in
stellar radii). Elómë describes it by:

| parameter | definition | notes |
|---|---|---|
| `rp` | $\sqrt{AB}$ | the **area-equivalent radius**: a circle of radius `rp` has the ellipse's area |
| `f` | $1 - B/A$ | the projected flattening, $0 \le f < 1$ |
| `theta` | the angle from the direction of motion at mid-transit to the long axis | degrees in `TransitParams`, radians in the array API |

so that

$$
A = \frac{r_p}{\sqrt{1-f}}, \qquad B = A\,(1-f) = r_p\sqrt{1-f}.
$$

Because `rp` is the area-equivalent radius, the transit depth stays close
to $r_p^2$ whatever the flattening, and `rp` keeps the meaning it has for
a spherical planet.

`theta` is measured from the direction in which the planet moves across
the star at mid-transit, positive towards the star's centre:
anticlockwise in the figure, where the planet crosses below the centre
($b > 0$). The axis is fixed on the sky for the whole transit, as a
planet's spin axis is, even though a curved orbit's direction of motion
turns slightly. The
orbit is the same as for a spherical planet: `t0`, `per`, `a`, `inc` (or
`b`), and `ecc`, `w` if eccentric, with $e \le 0.999$ (a spherical
planet takes any $e < 1$).

## Symmetries

- **`theta` has period $\pi$.** An ellipse is unchanged by a half turn,
  so `theta` and `theta + 180°` give identical light curves.
- **On a central transit, `theta` and $\pi -$ `theta` agree.** At $b = 0$
  the chord is a line of symmetry of the star, and reflecting across it
  maps `theta` to $\pi -$ `theta`. The two light curves agree to rounding
  at $b = 0$ and differ by $2\times10^{-5}$ at $b = 0.05$.
- **`b` and $-$`b` mirror `theta`.** A transit at $-b$ (`inc` above 90°)
  with $-$`theta` is the mirror image of one at $b$ with `theta`, and
  the light curves are identical. Which side of the star the planet
  crosses cannot be seen, so the data fix the sign of `theta` only
  relative to the sign of `b`.
- **`f` and `theta` trade against `b` and `rp`.** On near-central
  transits an aligned oblate planet and a round one at slightly different
  $b$ can look alike. That is a property of the data, and matters for
  sampling; see {doc}`fitting`.

## Two limb crossings, or more

Inside

$$
r_p \le (1-f)^{3/2}
$$

the planet's outline crosses the stellar limb at most twice. The limit
is 0.59 at $f = 0.3$ and 0.35 at $f = 0.5$. There the light curve takes
closed forms for one arc of the ellipse and one of the limb, and in
float32 the GPU kernels.

Beyond it the outline may be larger than the star (a planet around a
white dwarf), or long enough to cross the limb four times. Elómë then
cuts the ellipse at every limb crossing, integrates each piece inside
the star and each arc of the limb inside the ellipse, and covers the case
where the star is wholly hidden. For an outline larger than the star the
even terms are integrated along each arc by Gauss-Legendre, because
their Fourier sums cancel there. In float32 the GPU kernels carry this
general form too, built only into the kernels of a planet that needs it.
The contact rule splits each exposure at every point inside it where the
number of limb crossings changes, up to all eight an outline can have,
for transits and secondary eclipses alike. An exposure longer than the
whole event (a transit of a white dwarf lasts minutes) is still
integrated piece by piece.

Which form a call takes:

- **Python numbers and numpy arrays** choose for themselves.
- **`TransitModel`** chooses from the parameter values it can read:
  always eagerly and under `mx.grad`. Inside a caller's `mx.compile` or
  `mx.vmap`, where values cannot be read, it takes the two-crossing form.
- **An MLX array passed to `flux_dev_from_tau`** takes the general form
  only with `large_occultor=True`.

A call that takes the two-crossing form for a planet beyond its limit
gives NaN, never a wrong value. The flattening must lie in $[0, 1)$:
outside it, a Python number or numpy array raises `ValueError` and an MLX
array gives NaN.

## Spherical as a special case

- `f = None`, the default, is a spherical planet. It takes the spherical
  code paths, unchanged.
- `f = 0` is a spherical planet through the oblate machinery. It agrees
  with the spherical result to $2\times10^{-17}$.
- In float32, a flattening below $10^{-5}$ is evaluated with the spherical
  closed forms, since it moves the flux by less than $4\times10^{-8}$.
  The derivative with respect to `f` is still the oblate one; see
  {doc}`accuracy-and-cost`.
