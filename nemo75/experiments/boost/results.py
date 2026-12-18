"""Audit full-token parity, compare equal prompts, and combine independent repeats."""

from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

lab = Path(__file__).parent


def prior():
    result = {}
    for tag in ("short", "python", "edits"):
        for row in json.loads(
            (lab.parent / "draft" / ("schedule_" + tag + ".json")).read_text()
        ):
            result[row["prompt_hash"], row["limit"]] = row
    return result


def stats(runs):
    def total(k):
        return sum(r.get(k, 0) or 0 for r in runs)

    n = total("output_tokens") - len(runs)
    count = total("windows")
    proposed = total("proposals")
    accepted = total("accepted")
    times = [x["decode_tps"] for x in runs]
    hist = Counter()
    for r in runs:
        assert r["cached"] == r["input_tokens"]
        ps = r["mtp_proposed_at"] + [0]
        for j in range(len(ps) - 1):
            hist[j + 1] += ps[j] - ps[j + 1]
    assert sum(hist.values()) == count
    assert sum(d * w for d, w in hist.items()) == proposed
    depth = runs[0]["mtp_depth"]
    checked = [sum(r["mtp_proposed_at"][j] for r in runs) for j in range(depth)]
    passed = [sum(r["mtp_accepted_at"][j] for r in runs) for j in range(depth)]
    assert sum(checked) == proposed and sum(passed) == accepted
    # Counterfactuals at fixed window yield or fixed execution time.
    # Exclude TTFT and the at-most-one non-speculative trailing step.
    goal = 150 if all(r["input_tokens"] <= 4096 for r in runs) else 130
    window = sum(r["mtp_window_ms"] * r["windows"] for r in runs) / count
    yield_per = 1 + accepted / count
    return dict(
        verified_by_position=checked,
        matched_by_position=passed,
        required_window_ms=round(1000 * yield_per / goal, 4),
        required_yield=round(window * goal / 1000, 4),
        max_depth=depth,
        needed_acceptance_pct=round(
            100 * (window * goal / 1000 - 1) * count / proposed, 3
        ),
        calls=len(runs),
        decode_tps=round(n * 1000 / total("decode_ms"), 3),
        minimum=min(times),
        maximum=max(times),
        ttft_median=round(median(r["ttft_ms"] for r in runs), 3),
        ttft_max=max(r["ttft_ms"] for r in runs),
        warm_prefix_pct=round(100 * total("cached") / total("input_tokens"), 3),
        expert_hit_pct=round(100 * total("expert_hits") / total("expert_requests"), 3),
        window_ms=round(
            sum(r["mtp_window_ms"] * r["windows"] for r in runs) / count, 4
        ),
        tokens_per_window=round(1 + accepted / count, 4),
        acceptance_pct=round(100 * accepted / proposed, 3),
        lookup=[
            total(k)
            for k in (
                "mtp_lookup_windows",
                "mtp_lookup_proposed",
                "mtp_lookup_accepted",
            )
        ],
        widths=dict(hist),
        total=total("output_tokens"),
        visible=total("visible_tokens"),
        meets=sum(
            r["decode_tps"] >= (150 if r["input_tokens"] <= 4096 else 130) for r in runs
        ),
    )


def audit(tags):
    rows = []
    for tag in tags:
        rows.extend(json.loads((lab / ("service_" + tag + ".json")).read_text()))
    old = prior()
    history = []
    distinct = {}
    for r in rows:
        key = (r["prompt_hash"], r["limit"])
        base = r["direct"]
        assert not base["cached"]
        assert distinct.setdefault(key, base["sha256"]) == base["sha256"]
        if key in old:
            assert old[key]["direct"]["sha256"] == base["sha256"]
            history.append(old[key])
        assert len(r["runs"]) == 6
        for run in r["runs"]:
            assert run["sha256"] == base["sha256"]
            assert run["output_tokens"] == base["output_tokens"]
            assert run["input_tokens"] == base["input_tokens"]

    def select(data, mode, d):
        return [
            r
            for case in data
            for r in case["runs"]
            if r["mtp_depth"] == d and r["mtp_policy"] == mode
        ]

    result = dict(
        tags=tags,
        controls=len(rows),
        unique=len(distinct),
        also_checked_vs_previous=len(history),
        comparisons=6 * len(rows),
        verified_ids=sum(r["direct"]["output_tokens"] * 6 for r in rows),
        cold_tps=round(
            1000
            * sum(r["n"] for r in rows)
            / sum(r["direct"]["ttft_ms"] for r in rows),
            3,
        ),
        decode={},
    )
    for mode, d in [("cost", i) for i in range(1, 6)] + [("margin", 2)]:
        label = mode + str(d)
        runs = select(rows, mode, d)
        assert len(runs) == len(rows)
        s = stats(runs)
        oldruns = select(history, mode, d)
        if len(oldruns) == len(rows):
            s["old_tps"] = stats(oldruns)["decode_tps"]
            s["gain_pct"] = round(100 * (s["decode_tps"] / s["old_tps"] - 1), 3)
        print(
            label,
            s["decode_tps"],
            s.get("old_tps"),
            s["acceptance_pct"],
            s["window_ms"],
            s["expert_hit_pct"],
            s["widths"],
        )
        result["decode"][label] = s
    print(
        tags,
        result["cold_tps"],
        result["comparisons"],
        result["verified_ids"],
        len(history),
    )
    return result


if __name__ == "__main__":
    groups = sys.argv[1:] or ["short+repeat", "long", "boundary", "tiny"]
    report = {s: audit(s.split("+")) for s in groups}
    (lab / "checked.json").write_text(json.dumps(report, indent=2))
