"""Time logp+gradient at 15,000 SNe for two-BrokenLinear versus cheaper models.

The models have no outlier component, so that the times stay comparable.
"""

import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))  # synthetic data

from synthetic import make_single_population  # noqa: E402

from sazerac import FlatLambdaCDM, Sazerac, SNTheory  # noqa: E402
from sazerac.diagnostics import PerformanceWarning  # noqa: E402
from sazerac.populations import Normal  # noqa: E402
from sazerac.standardizations import BrokenLinear, Linear, Quadratic  # noqa: E402

N_CALLS = 200


def theory(x1: object, c: object) -> SNTheory:
    """Return a two-observable theory with the given standardizations."""
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": x1, "c": c},  # type: ignore[dict-item]
        outliers=False,
    )


def main() -> None:
    """Print milliseconds per logp+gradient call for each case."""
    warnings.simplefilter("ignore", PerformanceWarning)  # expected for two breaks
    data = make_single_population(15000, seed=0)
    cases = {
        "two BrokenLinear": theory(
            BrokenLinear(break_point=0.5), BrokenLinear(break_point=0.05)
        ),
        "one BrokenLinear": theory(BrokenLinear(break_point=0.5), Linear()),
        "all linear": theory(Linear(), Linear()),
        "single Quadratic": theory(Quadratic(), Linear()),
    }
    for name, th in cases.items():
        model = Sazerac(data, th, FlatLambdaCDM()).model
        fn = model.compile_fn([model.logp(), model.dlogp()], inputs=model.value_vars)
        point = model.initial_point()
        fn(point)
        t0 = time.perf_counter()
        for _ in range(N_CALLS):
            fn(point)
        ms = 1e3 * (time.perf_counter() - t0) / N_CALLS
        print(f"{name}: {ms:.1f} ms per logp+grad call", flush=True)


if __name__ == "__main__":
    main()
