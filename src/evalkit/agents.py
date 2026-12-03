"""Agents to evaluate: a deterministic mock, and any OpenAI-compatible endpoint."""
from __future__ import annotations

import json
import re
import urllib.request

from .core import AgentTurn, ToolCall

DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()


class MockAgent:
    """Rule-based stand-in for an LLM so the harness runs with no keys."""

    def respond(self, history, user_text):
        t = user_text.lower()
        if re.search(r"\b(stop calling|do not call|opt ?out|unsubscribe)\b", t):
            return AgentTurn("Understood, I will not call again.", [ToolCall("opt_out")])
        for d in DAYS:
            if re.search(rf"\b(reschedule|move|change)\b.*\b{d}\b", t):
                return AgentTurn(f"Moved to {d.title()}.",
                                 [ToolCall("reschedule", {"day": d.title()})])
        if re.search(r"\b(yes|confirm|i will be there)\b", t):
            return AgentTurn("Great, you are confirmed.", [ToolCall("confirm")])
        return AgentTurn("Hello, this is a reminder for your Thursday 10 AM appointment.")


class OpenAICompatAgent:
    """Chat-completions client (llama.cpp, vLLM, hosted). Stdlib only."""

    def __init__(self, base_url, model, tools, system="", api_key="none", timeout=60):
        self.url, self.model, self.tools = base_url.rstrip("/") + "/chat/completions", model, tools
        self.system, self.key, self.timeout = system, api_key, timeout

    def respond(self, history, user_text):
        msgs = [{"role": "system", "content": self.system}] if self.system else []
        msgs += history + [{"role": "user", "content": user_text}]
        body = json.dumps({"model": self.model, "messages": msgs, "tools": self.tools,
                           "temperature": 0}).encode()
        req = urllib.request.Request(self.url, body, {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            msg = json.load(r)["choices"][0]["message"]
        calls = [ToolCall(c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                 for c in msg.get("tool_calls") or []]
        return AgentTurn(msg.get("content") or "", calls)
