from pathlib import Path

from evalkit.agents import MockAgent
from evalkit.cli import DEMO_RUNS, _resolve_runs, main
from evalkit.core import Scenario, run_suite
from evalkit.results import build_results, summarize

ROOT = Path(__file__).parent.parent


def _scenarios():
    return [Scenario.load(p) for p in sorted((ROOT / "scenarios").glob("*.json"))]


def _results(runs=2):
    scs = _scenarios()
    return scs, run_suite(MockAgent, scs, runs=runs)


def test_summarize_counts_and_rates():
    scs, res = _results(runs=3)
    turns = {sc.name: len(sc.turns) for sc in scs}
    s = summarize(res, turns)
    assert s["runs"] == 12
    assert s["passed_runs"] == 12
    assert s["scenario_pass_rate"] == 1.0
    assert s["turns"] == 18
    assert s["failed_checks"] == 0
    assert s["turn_pass_rate"] == 1.0
    assert s["wer_mean"] == 0.25
    assert s["wer_samples"] == 6
    assert s["latency_p50_ms"] <= s["latency_p95_ms"] <= s["latency_max_ms"]


def test_summarize_counts_failures():
    sc = Scenario.load(ROOT / "tests/data/negative_control_should_fail.json")
    res = run_suite(MockAgent, [sc], runs=2)
    s = summarize(res, {sc.name: len(sc.turns)})
    assert s["passed_runs"] == 0
    assert s["scenario_pass_rate"] == 0.0
    assert s["failed_checks"] == 2
    assert s["turn_pass_rate"] == 0.0


def test_summarize_rejects_empty():
    try:
        summarize([], {})
    except ValueError as exc:
        assert "no results" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_build_results_has_sections_and_numbers():
    scs, res = _results(runs=2)
    md = build_results(res, {sc.name: len(sc.turns) for sc in scs}, 2)
    assert md.startswith("# Results")
    for section in ("## Summary", "## Per scenario", "## What this does not show"):
        assert section in md
    assert "scenario pass rate | 8/8 runs (100.0%)" in md
    assert "tool-call and reply check pass rate | 12/12 turns (100.0%)" in md
    assert "ASR WER mean | 0.250" in md
    assert "turn latency p95" in md
    assert "MockAgent" in md


def test_build_results_without_wer():
    sc = Scenario("plain", [])
    res = run_suite(MockAgent, [sc], runs=1)
    md = build_results(res, {sc.name: 0}, 1)
    assert "not measured" in md


def test_demo_writes_results_file(tmp_path):
    out = tmp_path / "RESULTS.md"
    assert main(["demo", "-r", "2", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "## Summary" in text
    assert "scenario pass rate | 8/8 runs" in text


def test_demo_rejects_zero_runs(tmp_path):
    assert main(["demo", "-r", "0", "--out", str(tmp_path / "r.md")]) == 2


def test_cli_summary_reports_p95(capsys=None):
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert main([str(ROOT / "scenarios"), "-r", "1"]) == 0
    out = buf.getvalue()
    assert "p50=" in out and "p90=" in out and "p95=" in out



def test_turn_rate_comes_from_the_runs_not_the_mapping():
    sc = Scenario.load(ROOT / "tests/data/negative_control_should_fail.json")
    res = run_suite(MockAgent, [sc], runs=2)
    turns = sum(len(r["latencies"]) for r in res)
    s = summarize(res, {})
    assert s["turns"] == turns
    assert s["passed_turns"] == max(0, turns - s["failed_checks"])
    assert 0.0 <= s["turn_pass_rate"] <= 1.0


def test_a_wrong_turn_count_cannot_produce_a_negative_rate():
    sc = Scenario.load(ROOT / "tests/data/negative_control_should_fail.json")
    res = run_suite(MockAgent, [sc], runs=2)
    s = summarize(res, {sc.name: 1})
    assert s["turn_pass_rate"] == 0.0
    assert s["passed_turns"] == 0


def test_results_file_reports_real_turn_counts_without_a_mapping():
    scs, res = _results(runs=2)
    turns = sum(len(r["latencies"]) for r in res)
    md = build_results(res, None, runs=2, generated_at="2026-12-24T10:00:00+05:30")
    assert f"/{turns} turns (" in md
    assert "-1/" not in md


def test_demo_default_run_count_matches_the_readme():
    """The README's one command is `demo` with no -r, and it overwrites RESULTS.md.

    With a default of 1 it replaced the committed 1000-run file with four runs and
    a 100% pass rate over six turns, which is not what the README says it ran.
    """
    assert DEMO_RUNS == 1000
    assert _resolve_runs(None, "demo") == DEMO_RUNS
    assert _resolve_runs(None, "scenarios") == 1
    assert _resolve_runs(7, "demo") == 7
