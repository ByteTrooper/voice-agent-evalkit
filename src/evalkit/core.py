from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .metrics import wer


@dataclass
class ToolCall:
    name: str
    args: dict = field(default_factory=dict)


@dataclass
class AgentTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


class Agent(Protocol):
    def respond(self, history: list[dict], user_text: str) -> AgentTurn: ...


@dataclass
class Turn:
    user: str
    expect_tool: str | None = None          # tool that must be called this turn
    expect_args: dict = field(default_factory=dict)  # subset of args that must match
    forbid_tool: bool = False               # no tool may be called this turn
    reply_regex: str | None = None          # must match the reply text
    asr_reference: str | None = None        # if set, WER of `user` vs this is recorded

    def __post_init__(self) -> None:
        # A turn that says nothing about which tool it expects cannot be
        # checked, so a half-written expectation is a scenario bug, not a pass.
        if self.expect_args and not self.expect_tool:
            raise ValueError("expect_args needs expect_tool; otherwise the args are never checked")
        if self.forbid_tool and self.expect_tool:
            raise ValueError("forbid_tool and expect_tool contradict each other")
        if not self.user or not self.user.strip():
            raise ValueError("user text must not be empty")
        if self.expect_tool is not None and (
            not isinstance(self.expect_tool, str) or not self.expect_tool.strip()
        ):
            raise ValueError("expect_tool must be a non-empty tool name")
        if not isinstance(self.expect_args, dict):
            raise ValueError("expect_args must be an object of argument names to values")
        if self.reply_regex is not None:
            if not isinstance(self.reply_regex, str) or not self.reply_regex:
                raise ValueError("reply_regex must be a non-empty string")
            try:
                re.compile(self.reply_regex)
            except re.error as exc:
                raise ValueError(f"reply_regex does not compile: {exc}") from None
        if self.asr_reference is not None and not isinstance(self.asr_reference, str):
            raise ValueError("asr_reference must be a string")


@dataclass
class Scenario:
    name: str
    turns: list[Turn]

    @classmethod
    def load(cls, path: str | Path) -> "Scenario":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        turns = []
        for i, t in enumerate(d["turns"], 1):
            try:
                turns.append(Turn(**t))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{Path(path).name} turn {i}: {exc}") from None
        return cls(d["name"], turns)


def _check(turn: Turn, out: AgentTurn) -> list[str]:
    errs = []
    names = [c.name for c in out.tool_calls]
    if turn.forbid_tool and names:
        errs.append(f"unexpected tool call {names}")
    if turn.expect_tool:
        match = [c for c in out.tool_calls if c.name == turn.expect_tool]
        if not match:
            errs.append(f"expected tool {turn.expect_tool}, got {names}")
        else:
            got = match[0].args
            for k, v in turn.expect_args.items():
                if got.get(k) != v:
                    errs.append(f"arg {k}: expected {v!r}, got {got.get(k)!r}")
    if turn.reply_regex and not re.search(turn.reply_regex, out.text):
        errs.append(f"reply {out.text!r} does not match /{turn.reply_regex}/")
    return errs


def run_scenario(agent_factory: Callable[[], Agent], sc: Scenario) -> dict:
    """Fresh agent per scenario; returns per-turn latency, WER and failures."""
    agent, history = agent_factory(), []
    latencies, wers, failures = [], [], []
    for i, t in enumerate(sc.turns):
        t0 = time.perf_counter()
        out = agent.respond(history, t.user)
        latencies.append(time.perf_counter() - t0)
        history += [{"role": "user", "content": t.user},
                    {"role": "assistant", "content": out.text}]
        if t.asr_reference is not None:
            wers.append(wer(t.asr_reference, t.user))
        failures += [f"turn {i + 1}: {e}" for e in _check(t, out)]
    return {"name": sc.name, "passed": not failures, "failures": failures,
            "latencies": latencies, "wers": wers}


def run_suite(agent_factory: Callable[[], Agent], scenarios: list[Scenario],
              runs: int = 1) -> list[dict]:
    return [run_scenario(agent_factory, sc) for sc in scenarios for _ in range(runs)]
