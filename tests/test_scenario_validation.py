import json
from pathlib import Path

from evalkit.core import Scenario, Turn

ROOT = Path(__file__).parent.parent


def _write(tmp_path, payload):
    p = tmp_path / "scenario.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    return p


def test_expect_args_without_expect_tool_is_rejected():
    try:
        Turn(user="move it to monday", expect_args={"day": "Monday"})
    except ValueError as exc:
        assert "expect_args needs expect_tool" in str(exc)
    else:
        raise AssertionError("a half-written expectation must not be accepted")


def test_forbid_and_expect_together_is_rejected():
    try:
        Turn(user="yes", forbid_tool=True, expect_tool="confirm")
    except ValueError as exc:
        assert "contradict" in str(exc)
    else:
        raise AssertionError("contradictory turn must not be accepted")


def test_empty_user_text_is_rejected():
    for bad in ("", "   "):
        try:
            Turn(user=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"empty user text {bad!r} must not be accepted")


def test_load_reports_file_and_turn_number(tmp_path):
    path = _write(tmp_path, {"name": "bad", "turns": [
        {"user": "hello"},
        {"user": "move it to monday", "expect_args": {"day": "Monday"}},
    ]})
    try:
        Scenario.load(path)
    except ValueError as exc:
        assert "turn 2" in str(exc) and "expect_args" in str(exc)
    else:
        raise AssertionError("load must reject the bad turn")


def test_load_reports_unknown_field(tmp_path):
    path = _write(tmp_path, {"name": "bad", "turns": [{"user": "hi", "expect_toolz": "x"}]})
    try:
        Scenario.load(path)
    except ValueError as exc:
        assert "turn 1" in str(exc)
    else:
        raise AssertionError("unknown field must be rejected")


def test_shipped_scenarios_still_load():
    scs = [Scenario.load(p) for p in sorted((ROOT / "scenarios").glob("*.json"))]
    assert len(scs) == 4
    assert all(sc.turns for sc in scs)



def test_invalid_reply_regex_is_rejected_at_load(tmp_path):
    path = _write(tmp_path, {"name": "bad", "turns": [{"user": "hi", "reply_regex": "["}]})
    try:
        Scenario.load(path)
    except ValueError as exc:
        assert "turn 1" in str(exc) and "reply_regex" in str(exc)
    else:
        raise AssertionError("a regex that does not compile must fail at load, not mid-run")


def test_expect_args_must_be_an_object():
    try:
        Turn(user="move it to monday", expect_tool="reschedule", expect_args=["day"])
    except ValueError as exc:
        assert "expect_args must be an object" in str(exc)
    else:
        raise AssertionError("a list of argument names must not be accepted")


def test_expect_tool_must_be_a_name():
    for bad in ("", "   ", 5):
        try:
            Turn(user="yes", expect_tool=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expect_tool {bad!r} must not be accepted")


def test_asr_reference_must_be_a_string():
    try:
        Turn(user="hello", asr_reference=5)
    except ValueError:
        pass
    else:
        raise AssertionError("a non-string asr_reference must not be accepted")
