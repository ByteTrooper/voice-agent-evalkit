import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from evalkit import Scenario, Turn, run_scenario, run_suite, wer, percentile
from evalkit.agents import MockAgent, OpenAICompatAgent
from evalkit.cli import main
from evalkit.report import render

ROOT = Path(__file__).parent.parent


def test_wer_basic():
    assert wer("a b c d", "a b c d") == 0
    assert wer("a b c d", "a x c") == 0.5  # 1 substitution + 1 deletion
    assert wer("", "") == 0 and wer("", "x") == 1


def test_percentile():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([1, 2, 3, 4], 90) == 4
    assert percentile([], 50) == 0


def test_shipped_scenarios_pass_with_mock():
    scs = [Scenario.load(p) for p in sorted((ROOT / "scenarios").glob("*.json"))]
    res = run_suite(MockAgent, scs, runs=3)
    assert len(res) == 12 and all(r["passed"] for r in res)


def test_negative_control_must_fail():
    sc = Scenario.load(ROOT / "tests/data/negative_control_should_fail.json")
    r = run_scenario(MockAgent, sc)
    assert not r["passed"] and "expected tool reschedule" in r["failures"][0]


def test_wrong_arg_and_forbidden_tool_detected():
    sc = Scenario("x", [Turn("move it to monday", expect_tool="reschedule",
                             expect_args={"day": "Friday"}),
                        Turn("yes", forbid_tool=True)])
    r = run_scenario(MockAgent, sc)
    assert len(r["failures"]) == 2


def test_wer_recorded_and_report():
    sc = Scenario("n", [Turn("hello", asr_reference="hello there")])
    out = render([run_scenario(MockAgent, sc)])
    assert "WER: mean=0.500" in out


def test_cli_exit_code(tmp_path, capsys):
    assert main([str(ROOT / "scenarios")]) == 0
    (tmp_path / "bad.json").write_text((ROOT / "tests/data/negative_control_should_fail.json").read_text())
    assert main([str(tmp_path)]) == 1


class _Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"choices": [{"message": {"content": "", "tool_calls": [
            {"function": {"name": "confirm", "arguments": "{}"}}]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_openai_compat_agent_against_stub_server():
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ag = OpenAICompatAgent(f"http://127.0.0.1:{srv.server_port}/v1", "m", tools=[])
        out = ag.respond([], "yes")
        assert [c.name for c in out.tool_calls] == ["confirm"]
    finally:
        srv.shutdown()
