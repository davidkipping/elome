"""Native against fathom coordinates, with and without a flow: fiducial fits.

A TESS-like sector (27 days at 2-minute cadence, 500 ppm per point) of a
planet with r = 0.1, a = 10 (a Sun-like density) and P = 3.5 days, under
the hybrid2 law. Three cases:

  b05     b = 0.5
  b09     b = 0.9 (the chord grazes the limb from inside: b = 1 - r)
  tidal   b = 0.5, fitted as a tidally locked triaxial ellipsoid (ellc's
          love model, ``tidal_q_from_hf``) with the fluid Love number h_f
          sampled in (0, 2) and a mass ratio of 1e-3; the data are b05's,
          made by a sphere (h_f = 0)

The same posterior is sampled four ways, always with anvil's ensemble
sampler (stretch and differential-evolution moves, half each, 512
walkers):

  native          r, b, a
  fathom          log_depth, zeta, log_t14 (coords="fathom")
  native + flow   anvil's flow mode on the native target
  fathom + flow   anvil's flow mode on the fathom target

The prior is the same in all four: uniform in r and b and in ln rho* (the
native targets put anvil.LogUniform on a, which at fixed P is uniform in ln
rho*), and uniform in h_f. Every run starts from the same ball of physical
parameters about the truth, as after an optimiser, mapped into its
coordinates.

A flow is trained on draws from a short plain ensemble run in its own
coordinates (the pilot): anvil's default, training from SMC prior draws,
needs a proper prior on every sampled coordinate, which fathom
coordinates do not have. Both flows are trained the same way, and the
pilot and the training are charged to the flow's runs.

Measured: wall-clock seconds of each stage, log-density evaluations, and
over the physical parameters (t0, P, r, b, ln rho*, q1, q2, [h_f], df0)
the bulk ESS and R-hat, walkers as chains. The headline is the time to
1,000 effective samples of the slowest parameter, fixed costs included.

    python benchmarks/bench_fathom.py --case b05 [--seeds 2]

Each (configuration, seed) runs in its own process, one at a time. Writes
the case into benchmarks/fathom.json. Run on a quiet machine.
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ("native", "fathom", "native_flow", "fathom_flow")
CASES = {"b05": {"b": 0.5, "tidal": False},
         "b09": {"b": 0.9, "tidal": False},
         "tidal": {"b": 0.5, "tidal": True}}

# the fiducial planet and data
PER, T0, RP, A = 3.5, 1.2345, 0.1, 10.0
Q = (0.5, 0.4)                      # hybrid2's q (elome.ld.hybrid2_from_q)
BASELINE, CADENCE, YERR = 27.0, 2.0 / 1440.0, 5e-4
MU, HF_BOX = 1e-3, (0.0, 2.0)       # the tidal case's mass ratio and h_f box
N_WALKERS = 512
WARMUP, SAMPLES, THIN = 1000, 3000, 3
PILOT_WARMUP, PILOT_SAMPLES = 500, 1000
FLOW_WARMUP = 200
FLOW_TRAIN = {}                     # anvil.flow.train's defaults
if os.environ.get("ELOME_BENCH_SMOKE"):
    WARMUP, SAMPLES, THIN = 20, 40, 1
    PILOT_WARMUP, PILOT_SAMPLES, FLOW_WARMUP = 20, 100, 10
    FLOW_TRAIN = {"rounds": 1, "round_warmup": 10, "round_samples": 50}


def phys_names(case):
    return (("t0", "period", "r", "b", "log_rho", "q1", "q2")
            + (("hf",) if CASES[case]["tidal"] else ()) + ("df0",))


def data(b, seed=11):
    import mlx.core as mx
    import numpy as np

    import elome
    from elome.ld import hybrid2_from_q_np
    t = np.arange(0.0, BASELINE, CADENCE)
    p = elome.TransitParams()
    p.t0, p.per, p.rp, p.a = T0, PER, RP, A
    p.inc = math.degrees(math.acos(b / A))
    p.ecc, p.w, p.limb_dark = 0.0, 90.0, "hybrid2"
    p.u = [float(x) for x in hybrid2_from_q_np(*Q)]
    flux = np.asarray(elome.TransitModel(p, t, dtype=mx.float64).light_curve(p))
    rng = np.random.default_rng(seed)
    return t, flux + YERR * rng.standard_normal(t.size)


class _FiniteOr:
    """A non-finite log-likelihood as -inf: the tidal model is NaN outside
    its domain (where no ellipsoid has the Love number asked for)."""

    def __init__(self, base):
        self.base = base

    def __call__(self, v):
        import mlx.core as mx
        ll = self.base(v)
        return mx.where(mx.isfinite(ll), ll, -mx.inf)

    def hi(self, v):
        import mlx.core as mx
        with mx.stream(mx.cpu):
            ll = self.base.hi(v)
            return mx.where(mx.isfinite(ll), ll, -mx.inf)


def tidal_model(period_ref, names):
    """The hybrid2 transit of a tidally locked ellipsoid, h_f sampled:
    v = (t0_off, p_off, r, b, a, q1, q2, hf, df0), x = (2, m)."""
    import mlx.core as mx

    from elome import flux_dev_from_tau, tidal_q_from_hf
    from elome.ld import hybrid2_from_q
    from elome.orbit import tau_from_epochs
    col = {n: i for i, n in enumerate(names)}

    def fn(v, x):
        period = period_ref + v[:, 1]
        tau = tau_from_epochs(x[0][None, :], x[1][None, :], v[:, 0:1], v[:, 1:2],
                              period[:, None])
        r, b, a = v[:, col["r"]], v[:, col["b"]], v[:, col["a"]]
        w1, w2 = hybrid2_from_q(v[:, col["q1"]], v[:, col["q2"]])
        mu = mx.full(r.shape, MU, dtype=v.dtype)
        tq = tidal_q_from_hf(v[:, col["hf"]], mu, a, r)
        dev = flux_dev_from_tau(tau, period, a, b, r, limb_dark="hybrid2",
                                u=mx.stack([w1, w2], axis=-1), tidal_q=tq,
                                mass_ratio=mu)
        return v[:, -1:] + dev

    return fn


def target(case, coords):
    import dataclasses

    import anvil
    from anvil.precision import ChunkedGaussianLogLike

    from elome.anvil import FathomLogLike, make_transit_target
    t, y = data(CASES[case]["b"])
    kw = {} if coords == "fathom" else {"priors": {"a": anvil.LogUniform()}}
    tt = make_transit_target(t, y, YERR, T0, PER, limb_dark="hybrid2",
                             coords=coords, **kw)
    if not CASES[case]["tidal"]:
        return tt
    # the same target with h_f before df0, on the tidal model
    names = tt.param_names[:-1] + ["hf", "df0"]
    native = [n if n not in ("log_depth", "zeta", "log_t14") else
              {"log_depth": "r", "zeta": "b", "log_t14": "a"}[n] for n in names]
    specs = (list(tt.transform.specs[:-1]) + [anvil.ParamSpec("hf", *HF_BOX)]
             + [tt.transform.specs[-1]])
    transform = anvil.Transform(specs)
    fn = tidal_model(tt.period_ref, native)
    loglike = _FiniteOr(ChunkedGaussianLogLike(fn, tt.x64, tt.y_fit, tt.yerr))
    if coords == "fathom":
        loglike = FathomLogLike(loglike, names, tt.period_ref, "hybrid2",
                                tt.loglike.boxes)
    tgt = anvil.TransformedLogDensity(loglike, transform, model_log_prob_hi=loglike.hi)
    if coords == "fathom":                            # takes sampled vectors
        model = fn
        fn = lambda v, x: model(loglike.native(v), x)  # noqa: E731
    return dataclasses.replace(tt, target=tgt, transform=transform, loglike=loglike,
                               model_fn=fn, param_names=names)


def start(case, tt, seed):
    """The same physical ball for every configuration at a seed."""
    import numpy as np
    rng = np.random.default_rng(1000 + seed)
    rows = []
    for _ in range(N_WALKERS):
        kw = dict(t0=T0 + 1e-4 * rng.standard_normal(),
                  period=PER + 1e-5 * rng.standard_normal(),
                  r=RP * (1 + 0.01 * rng.standard_normal()),
                  b=CASES[case]["b"] + 0.02 * rng.standard_normal(),
                  a=A * (1 + 0.01 * rng.standard_normal()),
                  q1=Q[0] + 0.02 * rng.standard_normal(),
                  q2=Q[1] + 0.02 * rng.standard_normal(),
                  df0=1e-5 * rng.standard_normal())
        if CASES[case]["tidal"]:
            kw["hf"] = rng.uniform(0.0, 0.1)
        rows.append(tt.model_params(**kw))
    return tt.transform.from_model_np(np.array(rows))


def worker(case, config, seed):
    import mlx.core as mx
    import numpy as np

    import anvil
    from anvil.kernels.ensemble import DEMove, EnsembleKernel, StretchMove

    coords = config.split("_")[0]
    flow = config.endswith("flow")
    tt = target(case, coords)
    ct = tt.target
    moves = [(StretchMove(), 0.5), (DEMove(), 0.5)]
    u0 = mx.array(start(case, tt, seed).astype(np.float32))
    assert np.all(np.isfinite(np.array(ct.log_prob(u0))))
    out = {"config": config, "seed": seed, "pilot_s": 0.0, "train_s": 0.0}
    refused = []

    if flow:
        t0 = time.perf_counter()
        pilot = anvil.run(EnsembleKernel(ct, moves=moves), ct, u0,
                          n_warmup=PILOT_WARMUP, n_samples=PILOT_SAMPLES, thin=5,
                          seed=seed)
        draws = np.asarray(pilot.get_chain(flat=True))
        out["pilot_s"] = time.perf_counter() - t0
        refused.append(bool(pilot.extras.get("compile_refused", False)))
        t0 = time.perf_counter()
        fl = anvil.flow.train(ct, draws=draws, n_chains=N_WALKERS, seed=seed,
                              **FLOW_TRAIN)
        out["train_s"] = time.perf_counter() - t0
        out["flow_is_efficiency"] = float(fl.report.is_efficiency)
        out["flow_warnings"] = list(fl.report.warnings)
        st = fl.wrap(ct)
        u_start, n_warm = fl.start(N_WALKERS, seed=seed), FLOW_WARMUP
    else:
        st, u_start, n_warm = ct, u0, WARMUP

    kern = EnsembleKernel(st, moves=moves)
    t0 = time.perf_counter()
    r0 = anvil.run(kern, st, u_start, n_warmup=n_warm, n_samples=1, seed=seed)
    out["warmup_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = anvil.run(kern, st, resume=r0, n_samples=SAMPLES, thin=THIN)
    U = np.asarray(res.get_chain())          # (n, walkers, d), the target's u
    out["sampling_s"] = time.perf_counter() - t0
    # the ensemble evaluates each walker once per iteration
    out["sampling_evals"] = N_WALKERS * SAMPLES * THIN
    refused += [bool(r.extras.get("compile_refused", False)) for r in (r0, res)]
    out["compile_refused"] = any(refused)

    names = phys_names(case)
    V = tt.transform.model_np(U.reshape(-1, U.shape[-1]).astype(np.float64))
    ph = tt.physical(V)
    X = np.stack([ph[k] for k in names], axis=-1).reshape(U.shape[0], U.shape[1], -1)
    d = anvil.diagnose(X.astype(np.float64), names=list(names))
    ess = np.asarray(d.ess_bulk, float)
    rhat = np.asarray(d.rhat, float)
    out["ess"] = {k: float(v) for k, v in zip(names, ess)}
    out["rhat"] = {k: float(v) for k, v in zip(names, rhat)}
    out["ess_min"] = float(np.nanmin(ess))
    out["slowest"] = names[int(np.nanargmin(ess))]
    out["rhat_max"] = float(np.nanmax(rhat))
    out["ess_per_s"] = out["ess_min"] / out["sampling_s"]
    out["ess_per_1k_evals"] = 1000.0 * out["ess_min"] / out["sampling_evals"]
    fixed = out["pilot_s"] + out["train_s"] + out["warmup_s"]
    out["fixed_s"] = fixed
    out["time_to_1000_s"] = fixed + 1000.0 / out["ess_per_s"]
    flat = X.reshape(-1, X.shape[-1])
    out["quantiles"] = {k: [float(x) for x in np.percentile(flat[:, i], [16, 50, 84])]
                        for i, k in enumerate(names)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="b05")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--worker", nargs=2, metavar=("CONFIG", "SEED"))
    ap.add_argument("--smoke", action="store_true",
                    help="tiny runs that only check the script works")
    a = ap.parse_args()
    if a.smoke:
        os.environ["ELOME_BENCH_SMOKE"] = "1"
    if a.worker:
        print(json.dumps(worker(a.case, a.worker[0], int(a.worker[1]))))
        return
    runs = []
    for seed in range(1, a.seeds + 1):
        for config in a.configs:
            out = subprocess.run([sys.executable, __file__, "--case", a.case,
                                  "--worker", config, str(seed)],
                                 capture_output=True, text=True)
            if out.returncode:
                sys.exit(out.stderr[-3000:])
            run = json.loads(out.stdout.strip().splitlines()[-1])
            runs.append(run)
            print(f"{a.case} {config:12s} seed {seed}: ESS_min {run['ess_min']:7.0f} "
                  f"({run['slowest']}), R-hat {run['rhat_max']:.3f}, "
                  f"{run['ess_per_s']:6.1f} ESS/s, fixed {run['fixed_s']:5.0f} s, "
                  f"to 1000 ESS {run['time_to_1000_s']:5.0f} s", flush=True)
    if a.smoke:
        return
    path = os.path.join(HERE, "fathom.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    cases = old.get("cases", {})
    cases[a.case] = {"b": CASES[a.case]["b"], "tidal": CASES[a.case]["tidal"],
                     "machine": platform.platform(), "runs": runs}
    with open(path, "w") as f:
        json.dump({"fiducial": {"period": PER, "t0": T0, "r": RP, "a": A, "q": Q,
                                "law": "hybrid2", "baseline_d": BASELINE,
                                "cadence_d": CADENCE, "yerr": YERR,
                                "mass_ratio": MU, "hf_box": HF_BOX},
                   "n_walkers": N_WALKERS, "warmup": WARMUP, "samples": SAMPLES,
                   "thin": THIN, "pilot": [PILOT_WARMUP, PILOT_SAMPLES],
                   "flow_warmup": FLOW_WARMUP, "cases": cases}, f, indent=1)


if __name__ == "__main__":
    main()
