"""Summarize service timings separately from laboratory placement-controlled trials."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        assert (
            len({row[k]["sha256"] for k in ("cold", "warm", "direct") if k in row}) == 1
        )
        for mode in ("cold", "warm", "direct"):
            if mode not in row:
                continue
            r = row[mode]
            n = r["input_tokens"]
            assert r["cached"] == (0 if mode == "cold" else n)
            groups[n, mode].append(r)
    for (n, mode), g in groups.items():
        total = len(g)
        time = sum(r["ttft_ms"] for r in g) * 0.001
        decode = sum(r["decode_ms"] for r in g) * 0.001
        generated = sum(r["output_tokens"] - 1 for r in g)
        complete = sum(r["finish"] == "eos" for r in g)
        detail = dict(
            n=n,
            mode=mode,
            count=total,
            ttft_median_ms=round(median(r["ttft_ms"] for r in g), 3),
            decode_weighted=round(generated / decode, 2),
            decode_min=min(r["decode_tps"] for r in g),
            decode_goal=sum(r["decode_tps"] >= 100 for r in g),
            eos=complete,
        )
        if mode == "cold":
            detail.update(
                prefill_weighted=round(n * total / time, 2),
                prefill_min=min(r["prefill_tps"] for r in g),
                prefill_goal=sum(r["prefill_tps"] >= 2000 for r in g),
            )
        if "visible_tokens" in g[0] and "wall_ms" in g[0]:
            detail.update(
                visible=sum(r["visible_tokens"] > 0 for r in g),
                visible_per_wall_second=round(
                    1000
                    * sum(r["visible_tokens"] for r in g)
                    / sum(r["wall_ms"] for r in g),
                    2,
                ),
                checked=sum(bool(r.get("matrix_checked")) for r in g),
            )
        if "keyword" in g[0]:
            detail.update(keyword=sum(r["keyword"] for r in g))
        yield detail


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        data = json.loads(Path(tag).read_text())
        for entry in summarize(data):
            print(json.dumps(entry))
