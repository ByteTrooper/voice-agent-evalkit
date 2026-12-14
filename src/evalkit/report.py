from collections import defaultdict

from .metrics import percentile


def render(results: list[dict]) -> str:
    by = defaultdict(list)
    for r in results:
        by[r["name"]].append(r)
    lines = ["| scenario | passed | failures (first) |", "| --- | --- | --- |"]
    for name, rs in by.items():
        ok = sum(r["passed"] for r in rs)
        first = next((r["failures"][0] for r in rs if r["failures"]), "")
        lines.append(f"| {name} | {ok}/{len(rs)} | {first} |")
    total = sum(r["passed"] for r in results)
    lat = [x * 1000 for r in results for x in r["latencies"]]
    wers = [w for r in results for w in r["wers"]]
    lines += ["", f"total: {total}/{len(results)} runs passed",
              f"turn latency ms: p50={percentile(lat, 50):.3f} "
              f"p90={percentile(lat, 90):.3f} p95={percentile(lat, 95):.3f} "
              f"max={max(lat, default=0):.3f} (n={len(lat)})"]
    if wers:
        lines.append(f"ASR WER: mean={sum(wers) / len(wers):.3f} over {len(wers)} utterances")
    return "\n".join(lines)
