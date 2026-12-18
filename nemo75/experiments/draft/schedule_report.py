"""Aggregate new decode experiments by policy and compare only equal work."""

import json
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median


def report(tag):
    rows = json.loads(Path(__file__).with_name(tag + ".json").read_text())
    groups = defaultdict(list)
    print(tag)
    for row in rows:
        for r in row["runs"]:
            assert r["sha256"] == row["direct"]["sha256"]
            groups[r["mtp_policy"], r["mtp_depth"], r["cut"], r["mask"]].append(r)
    print(
        "policy cap mirror mask requests acceptance% ms/w tok/w tok/s   actual_depth_hist"
    )
    for mode, samples in sorted(groups.items()):

        def total(key, samples=samples):
            return sum(r[key] for r in samples)

        count = total("windows")
        ms = sum(r["mtp_window_ms"] * r["windows"] for r in samples)
        proposed = list(map(sum, zip(*(r["mtp_proposed_at"] for r in samples)))) + [0]
        print(
            *mode,
            len(samples),
            round(100 * total("accepted") / total("proposals"), 2),
            round(ms / count, 3),
            round(1 + total("accepted") / count, 3),
            round(
                1000 * (total("output_tokens") - len(samples)) / total("decode_ms"), 3
            ),
            [a - b for a, b in pairwise(proposed)],
        )
        if mode[1] == 5 and mode[3] == 3 and "mtp_profile" in samples[0]:
            print("  depth count accepted% draft_us verify_us commit_us (medians)")
            for d in range(1, 6):
                traces = [t for r in samples for t in r["mtp_profile"] if t[0] == d]
                if not traces:
                    continue
                print(
                    " ",
                    d,
                    len(traces),
                    round(100 * sum(t[1] for t in traces) / (len(traces) * d), 2),
                    *[round(median(t[k] for t in traces), 2) for k in (2, 3, 4)],
                )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        report(tag)
