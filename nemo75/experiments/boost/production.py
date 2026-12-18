"""Measure the live Nano socket. New prefix per task, then exact replays."""

import argparse
from pathlib import Path
import sys
import json
from types import SimpleNamespace
from statistics import median

lab = Path(__file__).resolve().parent
root = lab.parents[1]
sys.path.insert(0, str(root))


def run(name):
    from experiments.draft.schedule import (
        Session,
        DEFAULT,
        MistralTokenizer,
        HOLDOUT,
        NEW,
        run_case,
    )

    NEW[:] = HOLDOUT
    s = Session.__new__(Session)
    s.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    rows = []
    cases = {
        "short": [(3840, i, 512) for i in range(8)],
        "long": [(520192, 3, 4096), (520192, 5, 1024), (520192, 4, 1024)],
        "repeat": [(3840, i, 512) for i in reversed(range(8))],
        "boundary": [(523776, 0, 512)],
        "extra": [(520192, i, 1024) for i in [0, 1, 6]],
        "mid": [(260096, 3, 1024), (131072, 2, 512), (65536, 1, 512), (16384, 4, 512)],
        "tiny": [(512, i, 512) for i in [2, 3, 5, 7]],
    }
    for n, i, limit in cases[name]:
        caps = [-1, -2, -3, -4, -5, 2]
        if name == "repeat":
            caps.reverse()
        args = SimpleNamespace(
            n=n,
            limit=limit,
            cached=False,
            edited=False,
            default_check=True,
            sweep=False,
            caps=caps,
            repeats=1,
            cut=None,
            profile=False,
        )
        run_case(args, i, s, rows, lab / ("service_" + name + ".json"))
        summarize(name)
        if name == "long" and i == 3:
            from experiments.boost.warm_checks import check

            check(s)


def summarize(name):
    src = lab / ("service_" + name + ".json")
    rows = json.loads(src.read_text())
    data = []
    for row in rows:
        ctrl = row["direct"]
        for run in row["runs"]:
            assert run["sha256"] == ctrl["sha256"]
        for tag in ("short", "python", "edits"):
            old = lab.parent / "draft" / ("schedule_" + tag + ".json")
            if not old.exists():
                continue
            for sample in json.loads(old.read_text()):
                if (
                    sample["prompt_hash"] == row["prompt_hash"]
                    and sample["limit"] == row["limit"]
                ):
                    assert sample["direct"]["sha256"] == ctrl["sha256"]
        for run in row["runs"]:
            assert (
                run["mtp_lookup_accepted"]
                <= run["mtp_lookup_proposed"]
                <= run["proposals"]
            )
            assert run["mtp_lookup_windows"] <= run["windows"]
            if run["mtp_depth"] == 1:
                assert run["mtp_lookup_windows"] == 0
        historic = lab / ("replay_" + str(row["n"]) + "_" + str(row["id"]) + ".json")
        if historic.exists():
            prior = json.loads(historic.read_text())["control"]
            if prior["output_tokens"] == ctrl["output_tokens"]:
                assert prior["sha256"] == ctrl["sha256"]

    def summarize_runs(calls):
        def total(k):
            return sum(r.get(k, 0) or 0 for r in calls)

        def ratio(a, b):
            return round(total(a) * 100 / max(1, total(b)), 3)

        n = total("output_tokens") - len(calls)
        windows = total("windows")
        elapsed = total("decode_ms")
        d = calls[0]["mtp_depth"]
        return dict(
            depth=d,
            policy=calls[0].get("mtp_policy"),
            cases=len(calls),
            ids=total("output_tokens"),
            decode_tps=round(1000 * n / elapsed, 3),
            min_tps=min(r["decode_tps"] for r in calls),
            max_tps=max(r["decode_tps"] for r in calls),
            median_ttft_ms=round(median(r["ttft_ms"] for r in calls), 3),
            hit_pct=ratio("expert_hits", "expert_requests"),
            windows=windows,
            acceptance_pct=ratio("accepted", "proposals"),
            window_ms=round(
                sum(r.get("windows", 0) * r.get("mtp_window_ms", 0) for r in calls)
                / max(1, windows),
                4,
            ),
            lookup_windows=total("mtp_lookup_windows"),
            lookup_proposed=total("mtp_lookup_proposed"),
            lookup_accepted=total("mtp_lookup_accepted"),
            visible=total("visible_tokens"),
            tokens_per_window=round(1 + total("accepted") / max(1, windows), 4)
            if windows
            else None,
            proposed=[sum(r["mtp_proposed_at"][j] for r in calls) for j in range(d)],
            accepted=[sum(r["mtp_accepted_at"][j] for r in calls) for j in range(d)],
        )

    data.append(summarize_runs([row["direct"] for row in rows]))
    for mode, d in [("cost", i) for i in range(1, 6)] + [("margin", 2)]:
        calls = [
            r
            for row in rows
            for r in row["runs"]
            if r["mtp_depth"] == d and r["mtp_policy"] == mode
        ]
        assert len(calls) == len(rows)
        data.append(summarize_runs(calls))
    doc = dict(
        cold_tps=round(
            sum(r["n"] for r in rows)
            * 1000
            / sum(r["direct"]["ttft_ms"] for r in rows),
            2,
        ),
        cold_ttft_ms=[r["direct"]["ttft_ms"] for r in rows],
        runs=data,
    )
    (lab / ("total_" + name + ".json")).write_text(json.dumps(doc, indent=2))
    print(
        name,
        len(rows),
        "cold",
        doc["cold_tps"],
        "decode",
        [r["decode_tps"] for r in data],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        (summarize if args.report else run)(name)
