"""Reweighting a paired comparison by dropping one task at a time."""

from collections import defaultdict
import json
from statistics import mean

from results import lab, prior


def read(*tags):
    by = defaultdict(list)
    for tag in tags:
        for c in json.loads((lab / ("service_" + tag + ".json")).read_text()):
            by[c["prompt_hash"], c["limit"]].append(c)
    return by


def time(c, depth):
    rows = [
        r for r in c["runs"] if r["mtp_policy"] == "cost" and r["mtp_depth"] == depth
    ]
    assert len(rows) == 1 and rows[0]["sha256"] == c["direct"]["sha256"]
    return rows[0]["decode_ms"]


def compare(tags):
    by = read(*tags)
    baseline = prior()
    tasks = []
    for key, cases in by.items():
        ctrl = cases[0]["direct"]
        assert all(c["direct"]["sha256"] == ctrl["sha256"] for c in cases)
        item = dict(task=cases[0]["id"], decode_ids=ctrl["output_tokens"] - 1)
        if key in baseline:
            assert ctrl["sha256"] == baseline[key]["direct"]["sha256"]
            item["previous"] = time(baseline[key], 5)
        for d in range(1, 6):
            item["d" + str(d)] = mean(time(c, d) for c in cases)
        tasks.append(item)
    report = dict(tags=tags, ms=tasks, deltas={})
    for key in ["previous", "d1", "d2", "d3", "d4"]:
        if not all(key in x for x in tasks):
            continue

        def gain(omit=-1):
            def total(k):
                return sum(r[k] for j, r in enumerate(tasks) if j != omit)

            return round(100 * (total(key) / total("d5") - 1), 3)

        drops = [gain(n) for n in range(len(tasks))]
        report["deltas"][key] = dict(
            wins=sum(x["d5"] < x[key] for x in tasks),
            tasks=len(tasks),
            gain_pct=gain(),
            omit_one_pct=[min(drops), max(drops)],
        )
    print(tags, report["deltas"])
    return report


if __name__ == "__main__":
    data = [compare(["short", "repeat"]), compare(["long"])]
    if (lab / "service_extra.json").exists():
        data.append(compare(["long", "extra"]))
    (lab / "sensitivity.json").write_text(json.dumps(data, indent=2))
