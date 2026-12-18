"""Show the position bias of the first observation after graph invalidation."""

import json
from pathlib import Path

lab = Path(__file__).parent
rows = [json.loads((lab / f"retune_{i}.json").read_text())["rows"] for i in range(8)]
assert all(len(row) == 8 for row in rows)


def summary(samples):
    def total(k):
        return sum(r[k] for r in samples)

    return dict(
        calls=len(samples),
        decode_tps=round(
            (total("output_tokens") - len(samples)) * 1000 / total("decode_ms"), 3
        ),
        acceptance_pct=round(100 * total("accepted") / total("proposals"), 3),
        window_ms=round(
            sum(r["mtp_window_ms"] * r["windows"] for r in samples) / total("windows"),
            4,
        ),
    )


data = {}
for i in range(4):
    data[str(i)] = summary([r for row in rows for r in row if r["setting"] == i])
for j in (0, -1):
    data["baseline_" + str(j)] = summary([row[j] for row in rows])
print(data)
(lab / "retune_summary.json").write_text(json.dumps(data, indent=2))
