"""Roman-scale benchmark: compile, logp+gradient and sampling time.

The default theories have one population and are fitted to data drawn with linear
truth, so the BrokenLinear break and slopes are weakly identified; its sampling time
reflects that misspecification and is not representative of a correctly specified fit.
The `broken_linear_truth` theory (not in the default set) draws data with a real break
instead, and `two_populations` (also not in the default set) fits a mixture to data
drawn from two populations. These theories leave the outlier component out, so that
their results stay comparable. `linear_outliers` (not in the default set) is `linear`
with it, which is what a default `SNTheory` builds, on data with 1% outliers.
"""

import argparse
import resource
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from pymc.blocking import DictToArrayBijection

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))  # synthetic data

from synthetic import (  # noqa: E402
    TRUTH,
    TWO_TRUTH,
    add_outliers,
    make_single_population,
    make_two_populations,
)

from sazerac import Outliers, Sazerac, SNPopulation, SNTheory  # noqa: E402
from sazerac.builder import DEFAULT_NODES, build_model  # noqa: E402
from sazerac.cosmology import FlatLambdaCDM  # noqa: E402
from sazerac.diagnostics import check_convergence  # noqa: E402
from sazerac.populations import Normal  # noqa: E402
from sazerac.standardizations import (  # noqa: E402
    BrokenLinear,
    Linear,
    Quadratic,
    Standardization,
)

DATA_SEED = 0
SAMPLE_SEED = 1
N_EVAL = 200
REPORT = ("M_B", "Om0", "x1_slope", "c_slope")

THEORIES: dict[str, Callable[[], tuple[Standardization, Standardization]]] = {
    "linear": lambda: (Linear(), Linear()),
    "broken_linear": lambda: (BrokenLinear(), Linear()),
    "quadratic": lambda: (Quadratic(), Linear()),
    "broken_linear_truth": lambda: (BrokenLinear(), Linear()),
    "two_populations": lambda: (Linear(), Linear()),
    "linear_outliers": lambda: (Linear(), Linear()),
}

# Data are drawn with a real x1 break (unequal slopes, break at the x1 mean).
BROKEN_TRUTH = {
    **TRUTH,
    "x1_slope_low": -0.20,
    "x1_slope_high": -0.05,
    "x1_break_point": 0.0,
}
BROKEN_REPORT = ("M_B", "Om0", "x1_slope_low", "x1_slope_high", "x1_break_point")
TWO_REPORT = ("M_B", "Om0", "x1_mu_fast", "x1_mu_slow", "x1_slope", "c_slope")
OUTLIER_FRACTION = 0.01
OUTLIER_REPORT = (*REPORT, "sigma_int", "outlier_fraction")
DEFAULT_THEORIES = ["linear", "broken_linear", "quadratic"]


def peak_rss_gb() -> float:
    """Peak resident memory in GB (ru_maxrss is bytes on macOS, KiB on Linux)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1e9 if sys.platform == "darwin" else 1e6)


def run(name: str, n_sn: int, draws: int, tune: int, chains: int) -> None:
    """Time model build and compile, logp+gradient evaluation and sampling."""
    x1, c = THEORIES[name]()
    truth, report_names = TRUTH, REPORT
    if name == "broken_linear_truth":
        truth, report_names = BROKEN_TRUTH, BROKEN_REPORT
        data = make_single_population(
            n_sn, seed=DATA_SEED, truth=truth, x1_shift=BrokenLinear()
        )
    elif name == "two_populations":
        truth, report_names = TWO_TRUTH, TWO_REPORT
        data = make_two_populations(n_sn, seed=DATA_SEED)
    elif name == "linear_outliers":
        truth = TRUTH | {"outlier_fraction": OUTLIER_FRACTION}
        report_names = OUTLIER_REPORT
        data = make_single_population(n_sn, seed=DATA_SEED)
        n_outliers = round(OUTLIER_FRACTION * n_sn)
        data = add_outliers(data, n_outliers, seed=DATA_SEED + 1)
    else:
        data = make_single_population(n_sn, seed=DATA_SEED)
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": x1, "c": c},
        outliers=Outliers() if name == "linear_outliers" else False,
    )
    if name == "two_populations":
        theory = theory.replace(
            populations=[
                SNPopulation(p, distributions={"x1": Normal()})
                for p in ("fast", "slow")
            ],
            order_by="x1",
        )
    cosmology = FlatLambdaCDM()

    t0 = time.perf_counter()
    model = build_model(data, theory, cosmology, n_quadrature=DEFAULT_NODES)
    func = model.logp_dlogp_function(ravel_inputs=True)
    func.set_extra_values({})
    point = DictToArrayBijection.map(model.initial_point()).data
    func(point)
    print(f"{name}: compile_s={time.perf_counter() - t0:.2f}", flush=True)

    rng = np.random.default_rng(SAMPLE_SEED)
    points = [point + 1e-3 * rng.standard_normal(point.shape) for _ in range(N_EVAL)]
    t0 = time.perf_counter()
    for p in points:
        func(p)
    per_call = (time.perf_counter() - t0) / N_EVAL
    print(f"{name}: logp_dlogp_ms={1e3 * per_call:.3f} (mean of {N_EVAL})", flush=True)

    t0 = time.perf_counter()
    idata = Sazerac(data, theory, cosmology).sample(
        draws=draws, tune=tune, chains=chains, random_seed=SAMPLE_SEED
    )
    wall = time.perf_counter() - t0
    report = check_convergence(idata)
    print(
        f"{name}: sample_wall_s={wall:.1f} (draws={draws}, tune={tune}, "
        f"chains={chains}; includes model build, SNData validation, nutpie compile)",
        flush=True,
    )
    print(
        f"{name}: max_rhat={report.max_rhat:.4f} min_ess_bulk={report.min_ess_bulk:.0f}"
        f" divergences={report.n_divergent}",
        flush=True,
    )
    stats = idata["sample_stats"].to_dataset()
    extra = [
        f"mean_{v}={float(stats[v].mean()):.1f}"
        for v in ("n_steps", "tree_depth", "depth")
        if v in stats
    ]
    print(
        f"{name}: " + (" ".join(extra) or "no n_steps/depth in sample_stats"),
        flush=True,
    )
    post = idata["posterior"].to_dataset()
    est = [
        f"{v}={float(post[v].median()):.3f} (truth {truth[v]})"
        for v in report_names
        if v in post and v in truth
    ]
    if "fraction" in post:
        fraction = float(post["fraction"].sel(population="fast").median())
        est.append(f"fraction_fast={fraction:.3f} (truth {truth['fraction_fast']})")
    print(f"{name}: medians " + ", ".join(est), flush=True)
    print(f"{name}: peak_rss_gb={peak_rss_gb():.2f}", flush=True)


def main() -> None:
    """Run the benchmark for each theory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="1,000 SNe, short chains")
    parser.add_argument("--theory", choices=list(THEORIES), action="append")
    args = parser.parse_args()
    n_sn, draws, tune = (1_000, 100, 100) if args.quick else (15_000, 500, 500)
    print(f"n_sn={n_sn} nodes={DEFAULT_NODES} data_seed={DATA_SEED}", flush=True)
    for name in args.theory or DEFAULT_THEORIES:
        run(name, n_sn, draws, tune, chains=4)


if __name__ == "__main__":
    main()
