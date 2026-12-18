"""Weighted decode rates and per-position acceptance from depth.py runs."""

from collections import defaultdict
import json
from pathlib import Path
import sys


def report(path):
    groups = defaultdict(list)
    rows = json.loads(path.read_text())
    for row in rows:
        control = row["direct"]
        groups[0].append(control)
        for r in row["runs"]:
            assert (
                r["sha256"] == control["sha256"]
                and r["output_tokens"] == control["output_tokens"]
            )
            groups[r["mtp_depth"]].append(r)
    print(
        path.stem,
        "depth runs output tok/s acceptance ms/window tok/window verified/generated accepted/verified by position",
    )
    for d, g in sorted(groups.items()):

        def total(k):
            return sum(r[k] for r in g)

        tokens = total("output_tokens")
        tps = (tokens - len(g)) * 1000 / total("decode_ms")
        print(d, len(g), tokens, round(tps, 3), end=" ")
        if not d:
            print()
            continue
        w = total("windows")
        ms = sum(r["mtp_window_ms"] * r["windows"] for r in g)
        print(
            round(100 * total("accepted") / total("proposals"), 2),
            round(ms / w, 3),
            round(1 + total("accepted") / w, 3),
            f"{total('proposals')}/{total('mtp_generated')}",
            end=" ",
        )
        for a, p in zip(
            zip(*(r["mtp_accepted_at"] for r in g)),
            zip(*(r["mtp_proposed_at"] for r in g)),
        ):
            print(f"{sum(a)}/{sum(p)}", end=" ")
        print()
    for row in rows:
        print(
            row["id"],
            ", ".join(f"{r['mtp_depth']}={r['decode_tps']:.1f}" for r in row["runs"]),
        )


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["depth_short", "depth_long"]:
        report(Path(__file__).with_name(tag + ".json"))
