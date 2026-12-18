"""Pair controls across policies. Each question gets equal weight in the relative speed."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def compare(tags):
    rows = []
    for tag in tags:
        rows.extend(json.loads(Path(__file__).with_name(tag + ".json").read_text()))
    print(
        "prompts",
        len(rows),
        "IDs",
        sum(r["direct"]["output_tokens"] for r in rows),
        "runs",
        sum(len(r["runs"]) for r in rows),
    )
    groups = defaultdict(list)
    keys = {(policy, k) for k in range(2, 6) for policy in ("margin", "cost")}
    for r in rows:
        mode = lambda t: (t["mtp_policy"], t["mtp_depth"])
        control = r["direct"]
        assert {mode(t) for t in r["runs"]} == keys
        baseline = statistics.mean(
            t["decode_ms"] for t in r["runs"] if mode(t) == ("margin", 2)
        )
        speeds = []
        for k in sorted(keys):
            trials = [t for t in r["runs"] if mode(t) == k]
            assert all(
                t["sha256"] == control["sha256"]
                and t["cached"] == r["n"]
                and t["mask"] == 3
                and "mtp_profile" not in t
                for t in trials
            )
            elapsed = statistics.mean(t["decode_ms"] for t in trials)
            groups[k].append((trials, baseline / elapsed))
            speeds.append(round(1000 * (control["output_tokens"] - 1) / elapsed, 2))
        print(
            r["n"],
            r["id"],
            control["cached"],
            control["output_tokens"],
            control["finish"],
            speeds,
        )
    print("policy cap acceptance% ms/w tok/w weighted_tps geometric_relative% wins")
    for key, items in sorted(groups.items()):
        g = [t for trials, _ in items for t in trials]

        def total(k, samples=g):
            return sum(t[k] for t in samples)

        print(
            *key,
            round(100 * total("accepted") / total("proposals"), 2),
            round(
                sum(t["windows"] * t["mtp_window_ms"] for t in g) / total("windows"), 3
            ),
            round(1 + total("accepted") / total("windows"), 3),
            round(1000 * (total("output_tokens") - len(g)) / total("decode_ms"), 2),
            round((statistics.geometric_mean(rel for _, rel in items) - 1) * 100, 2),
            sum(rel > 1 for _, rel in items),
        )


if __name__ == "__main__":
    compare(sys.argv[1:] or ["schedule_python", "schedule_edits", "schedule_short"])
