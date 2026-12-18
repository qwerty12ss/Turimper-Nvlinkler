"""Align low-rate NVML measurements to complete runs using the client log."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import os

lab = Path(__file__).parent
state = (
    Path(os.environ.get("TURIMPER_STATE", Path.home() / ".local/state/nemo75"))
    / "sprint"
)
runs = json.loads((lab / "service_long.json").read_text())


def seconds(t):
    hour, minute, second = t.split(":")
    return int(hour) * 3600 + int(minute) * 60 + float(second)


def phases():
    for line in (state / "live.log").read_text().splitlines():
        p = line.split()
        if len(p) < 4 or p[1] != "begin" or p[3] != "520192":
            continue
        row = next((x for x in runs if x["id"] == int(p[2])), None)
        if not row:
            continue
        start = seconds(p[0])
        base = row["direct"]
        first = start + base["ttft_ms"] / 1000
        greedy = first + base["decode_ms"] / 1000
        finish = greedy + sum(
            (x["decode_ms"] + x["ttft_ms"]) / 1000 for x in row["runs"]
        )
        # Ignore the few seconds at both boundaries. Capturing the first
        # document starts after the prefill is already underway.
        yield start + 3, first - 3, "prefill"
        yield first + 3, greedy - 3, "greedy"
        yield greedy + 3, finish - 3, "speculative"


bands = list(phases())
data = defaultdict(list)
with (state / "service_gpu.csv").open() as src:
    reader = csv.reader(src, skipinitialspace=True)
    next(reader)
    for t, d, *x in reader:
        ts = seconds(t.split()[1])
        for a, b, phase in bands:
            if a < ts < b:
                data[phase, d].append(list(map(float, x)))
report = {}
for (phase, d), rows in sorted(data.items()):
    power, temp, sm, free, util, mem, bw = zip(*rows)
    rec = dict(
        samples=len(rows),
        power_W=round(mean(power), 2),
        peak_temperature_C=max(temp),
        avg_clock_MHz=round(mean(sm), 1),
        min_free_MiB=min(free),
        avg_util_pct=round(mean(util), 2),
        memory_active_pct=round(mean(mem), 2),
        memory_clock_MHz=round(mean(bw), 1),
    )
    report.setdefault(phase, {})[d] = rec
    print(phase, d, *rec.values())
(lab / "live_gpu.json").write_text(json.dumps(report, indent=2))
