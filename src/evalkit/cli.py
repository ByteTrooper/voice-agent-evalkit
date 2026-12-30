import argparse
import sys
from pathlib import Path

from .agents import MockAgent
from .core import Scenario, run_suite
from .report import render
from .results import build_results, write_results

DEMO = "demo"
# The README's one command is the 1000-run demo. A bare scenario dir keeps 1 run,
# which is enough to see whether the scenarios pass.
DEMO_RUNS = 1000


def _load(dir_path):
    return [Scenario.load(p) for p in sorted(Path(dir_path).glob("*.json"))]


def _shipped_scenarios_dir():
    """The scenarios/ dir in the repo, whether run from the root or elsewhere."""
    here = Path.cwd() / "scenarios"
    if here.is_dir():
        return here
    return Path(__file__).resolve().parents[2] / "scenarios"


def _resolve_runs(explicit, scenarios):
    """Runs per scenario when -r is not given.

    `demo` with no -r must match what the README says it does, because the same
    command overwrites the committed RESULTS.md: a silent 1 run there replaces
    1000-run numbers with four, and a 100% rate over six turns.
    """
    if explicit is not None:
        return explicit
    return DEMO_RUNS if scenarios == DEMO else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evalkit")
    ap.add_argument("scenarios", nargs="?", default="scenarios",
                    help="dir of scenario .json files, or 'demo' to run the shipped "
                         "scenarios and write RESULTS.md")
    ap.add_argument("-r", "--runs", type=int, default=None,
                    help="runs per scenario (demo: 1000, a scenario dir: 1)")
    ap.add_argument("--out", default="RESULTS.md",
                    help="demo only: where to write the results file")
    a = ap.parse_args(argv)

    runs = _resolve_runs(a.runs, a.scenarios)
    if a.scenarios == DEMO:
        return _demo(runs, a.out)

    scs = _load(a.scenarios)
    res = run_suite(MockAgent, scs, runs)
    print(render(res))
    return 0 if all(r["passed"] for r in res) else 1


def _demo(runs, out):
    if runs < 1:
        print("runs must be >= 1", file=sys.stderr)
        return 2
    scs = _load(_shipped_scenarios_dir())
    if not scs:
        print("no scenarios found", file=sys.stderr)
        return 2
    res = run_suite(MockAgent, scs, runs)
    print(render(res))
    content = build_results(res, {sc.name: len(sc.turns) for sc in scs}, runs)
    path = write_results(out, content)
    print(f"\nwrote {path}")
    return 0 if all(r["passed"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
