"""Combine depth counters and isolated SM75 kernel timings. No end-to-end predictions."""

from pathlib import Path
import csv
import json
from statistics import median, mean
from collections import defaultdict

here = Path(__file__).parent
scores = defaultdict(list)
dense = defaultdict(list)
counts = {
    "recurrent_qkv": 32,
    "recurrent_o": 32,
    "attention_qkv": 8,
    "attention_o": 8,
    "ffn_in": 28,
    "ffn_out": 28,
    "large_in": 4,
    "large_out": 4,
}
with (here / "width_probe.csv").open() as f:
    for r in csv.DictReader(f):
        w, m, t = int(r["width"]), int(r["mode"]), float(r["median_us"])
        if r["kernel"] == "index":
            scores[w, m].append(t)
        else:
            dense[w, m, r["kernel"]].append(t)


def index(w, m):
    return median(scores[w, m])


def mat(w, m):
    # Exclude sampled vocabulary projection. Both ranks run concurrently.
    return sum(k * mean(dense[w, m, op]) for op, k in counts.items()) / 1000


print(
    "rows, scalar, local, cuts 98304/131072/163840/196608 us, serial dense proxy (ms) rows1/2"
)
for w in range(2, 7):
    print(
        w,
        *[round(index(w, m), 2) for m in [0, 1, 98304, 131072, 163840, 196608]],
        *[round(mat(w, m), 3) for m in (0, 2)],
    )
for name in ["short", "long"]:
    data = json.loads((here / f"depth_{name}.json").read_text())
    for cap in [2, 4, 5]:
        rows = [r for item in data for r in item["runs"] if r["mtp_depth"] == cap]
        n = sum(r["windows"] for r in rows)
        elapsed = sum(r["decode_ms"] for r in rows)
        tps = sum(r["output_tokens"] - 1 for r in rows) * 1000 / elapsed
        if cap == 2:
            ref = tps
            base_ms = elapsed / n
        at = list(map(sum, zip(*(r["mtp_proposed_at"] for r in rows)))) + [0]
        freq = {i + 2: (a - b) / n for i, (a, b) in enumerate(zip(at, at[1:]))}
        assert sum(at[:-1]) == sum(r["proposals"] for r in rows)
        # Uniform saving required on windows checking three or more proposals,
        # if only the wide paths improve and MTP-2 stays unchanged.
        need = (elapsed - sum(r["output_tokens"] - 1 for r in rows) * 1000 / ref) / n
        print(
            name,
            cap,
            "depth %",
            *[round(100 * p, 2) for p in freq.values()],
            "need ms",
            round(need, 3),
            "per wide",
            round(need * n / at[2], 3) if cap > 2 else "-",
        )
        if name == "long":
            for cut in (98304, 196608):
                delta = sum(
                    p * 8 * (index(w, 98304 if w <= 3 else 0) - index(w, cut)) / 1000
                    for w, p in freq.items()
                )
                print("  index isolated delta ms", cut, round(delta, 3))
            if cap == 2:
                baseline_delta = delta
            # Sensitivity only, assuming all of the narrow index savings
            # survive in the full model. Re-evaluate against live MTP-2.
            threshold = (elapsed / n - need) * (1 - baseline_delta / base_ms)
            print(
                "  hypothetical parity ms/window",
                round(threshold, 3),
                "saving required",
                round(elapsed / n - threshold, 3),
            )
        print(
            "  dense isolated delta ms",
            round(
                sum(p * (mat(w, 0) - mat(w, 2)) for w, p in freq.items() if w > 3), 3
            ),
        )
