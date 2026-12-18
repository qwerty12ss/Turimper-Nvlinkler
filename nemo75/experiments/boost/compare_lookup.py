"""Combine independent answer-local lookup experiments."""

from pathlib import Path
import json

lab = Path(__file__).parent


def report(label, paths):
    records = []
    for src in paths:
        doc = json.loads(src.read_text())
        for r in doc["rows"]:
            assert r["sha256"] == doc["greedy"]["sha256"]
            records.append(r)
    print(label)
    data = []
    for setting in (0, 1, 2, 3):
        calls = [r for r in records if r["setting"] == setting]

        def total(k):
            return sum(r[k] for r in calls)

        spans = [v for r in calls for v in r["lookup"]]
        row = dict(
            setting=setting,
            calls=len(calls),
            decode_tps=round(
                (total("output_tokens") - len(calls)) * 1000 / total("decode_ms"), 3
            ),
            acceptance_pct=round(100 * total("accepted") / total("proposals"), 3),
            window_ms=round(
                sum(r["mtp_window_ms"] * r["windows"] for r in calls)
                / total("windows"),
                4,
            ),
            found=len(spans),
            accepted=sum(v[3] for v in spans),
            proposed=sum(v[2] for v in spans),
        )
        print(*row.values())
        data.append(row)
    return data


if __name__ == "__main__":
    data = dict(
        short=report("short", sorted(lab.glob("lookup_[0-7].json"))),
        long=report("long", [lab / "lookup_long.json"]),
    )
    (lab / "lookup_summary.json").write_text(json.dumps(data, indent=2))
