import argparse
import sys
from pathlib import Path

from .agents import MockAgent
from .core import Scenario, run_suite
from .report import render


def main(argv=None):
    ap = argparse.ArgumentParser(prog="evalkit")
    ap.add_argument("scenarios", nargs="?", default="scenarios", help="dir of scenario .json files")
    ap.add_argument("-r", "--runs", type=int, default=1)
    a = ap.parse_args(argv)
    scs = [Scenario.load(p) for p in sorted(Path(a.scenarios).glob("*.json"))]
    res = run_suite(MockAgent, scs, a.runs)
    print(render(res))
    return 0 if all(r["passed"] for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
