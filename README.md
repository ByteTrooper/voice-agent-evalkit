# voice-agent-evalkit

A small, dependency-free harness for evaluating tool-calling voice agents with scripted multi-turn scenarios. It checks what a voice agent must get right and is cheap to run in CI:

- the right tool called (or not called) on each turn, with the right arguments
- the reply text (regex check, no LLM judge)
- ASR word error rate on scripted utterances
- per-turn latency percentiles

It ships with a deterministic `MockAgent`, so the whole suite runs offline with no keys. `OpenAICompatAgent` points the same scenarios at any OpenAI-compatible chat-completions endpoint (llama.cpp `llama-server`, vLLM, hosted APIs).

## Quick start

```sh
uv venv && uv pip install -r requirements.txt   # only pytest
PYTHONPATH=src .venv/bin/python -m evalkit.cli scenarios -r 100
.venv/bin/pytest -q
```

Scenarios are JSON, one file each:

```json
{"name": "reschedule", "turns": [
  {"user": "Please move it to monday", "expect_tool": "reschedule", "expect_args": {"day": "Monday"}}]}
```

Turn fields: `expect_tool`, `expect_args` (subset match), `forbid_tool`, `reply_regex`, `asr_reference` (records WER of `user` against it).

## Layout

```
src/evalkit/core.py     Scenario/Turn/Agent protocol, per-turn checks, runner (fresh agent per run)
src/evalkit/metrics.py  word error rate, nearest-rank percentile
src/evalkit/agents.py   MockAgent, OpenAICompatAgent (stdlib urllib)
src/evalkit/report.py   markdown table + latency/WER summary
scenarios/              4 sample scenarios (confirm, reschedule, opt_out, asr_noise)
tests/                  pytest, incl. a negative control that must fail and a stub HTTP server
```

## Measured output

`evalkit scenarios -r 1000` on one laptop CPU, MockAgent:

```
total: 4000/4000 runs passed
turn latency ms: p50=0.004 p90=0.010 max=0.779 (n=6000)
ASR WER: mean=0.250 over 2000 utterances
```

`pytest`: 8 tests pass.

## Limitations

- The numbers above only show that the harness works and is fast. The latency is the rule-based mock's, not an LLM's; the WER is computed on two hand-written utterance pairs, not on a real ASR.
- The mock is intentionally trivial. Real evidence needs a real agent behind `OpenAICompatAgent`. That path is tested only against a local stub server.
- Reply checks are regexes; they test language/keywords, not fluency or correctness.
- Latency is wall time of `respond()` only: no audio, no streaming time-to-first-token.
- Tool-call matching takes the first call with the expected name.

MIT, see LICENSE.
