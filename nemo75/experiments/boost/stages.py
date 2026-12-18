"""Profile warm windows after timing runs. Do not mix these with throughput tests."""

import argparse
from pathlib import Path
import sys
import json
from statistics import median
from types import SimpleNamespace

lab = Path(__file__).resolve().parent
root = lab.parents[1]
sys.path.insert(0, str(root))
from experiments.draft.schedule import (
    Session,
    MistralTokenizer,
    DEFAULT,
    NEW,
    HOLDOUT,
    run_case,
)


def stage_stats(rows):
    data = []
    for row in rows:
        for r in sorted(row["runs"], key=lambda x: x["mtp_depth"]):
            frames = r.pop("mtp_profile")
            assert len(frames) == r["windows"]
            assert sum(a[1] for a in frames) == r["accepted"]
            assert sum(a[0] for a in frames) == r["proposals"]
            grouped = []
            for d in range(1, 6):
                xs = [a for a in frames if a[0] == d]
                if not xs:
                    continue
                grouped.append(
                    dict(
                        proposed=d,
                        count=len(xs),
                        accepted=sum(a[1] for a in xs),
                        median_us=[
                            round(median(a[i] for a in xs), 2) for i in [2, 3, 4]
                        ],
                    )
                )
            avg = [
                round(sum(a[i] for a in frames) / len(frames) / 1000, 4)
                for i in [2, 3, 4]
            ]
            metrics = dict(
                n=row["n"],
                task=row["id"],
                cap=r["mtp_depth"],
                count=len(frames),
                draft_ms=avg[0],
                verify_ms=avg[1],
                commit_ms=avg[2],
                other_ms=round(r["mtp_window_ms"] - sum(avg), 4),
                window_ms=r["mtp_window_ms"],
                by_width=grouped,
            )
            print(
                row["n"],
                r["mtp_depth"],
                avg,
                metrics["other_ms"],
                metrics["window_ms"],
                flush=True,
            )
            data.append(metrics)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="+", type=int)
    args = parser.parse_args()
    NEW[:] = HOLDOUT
    s = Session.__new__(Session)
    s.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    rows = []
    for n in args.sizes:
        j = 3 if n > 3840 else 1
        spec = SimpleNamespace(
            n=n,
            limit=512,
            cached=False,
            edited=False,
            default_check=True,
            sweep=False,
            caps=[-1, -2, -3, -4, -5],
            repeats=1,
            cut=None,
            profile=True,
        )
        run_case(spec, j, s, rows, lab / "service_profile.json")
        prev = "choose_long" if n > 3840 else "choose_short"
        ref = json.loads((lab / (prev + ".json")).read_text())["greedy"]
        assert rows[-1]["direct"]["sha256"] == ref["sha256"]
    report = stage_stats(rows)
    (lab / "stages.json").write_text(json.dumps(report, indent=2))
