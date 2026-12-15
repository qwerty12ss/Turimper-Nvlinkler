"""Recompute the H5 release tables with the standard library, without model weights."""
import csv
import math
import statistics
from pathlib import Path

BASE = Path(__file__).parent / "results"
LENGTHS = (128, 256, 512)


def read(name, **where):
    with (BASE / (name + ".csv")).open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in where.items())]


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"{a} != {b}")


def avg(rows, key):
    return statistics.mean(float(r[key]) for r in rows)


def clean(k):
    runs = read("performance", k=k)
    assert [r["build"] for r in runs] == ["H", "H5-1", "H5-2"]
    ref, *test = runs
    edges = read("k7", k=k)
    assert len(edges) == 3
    for r, e in zip(runs, edges):
        n = int(r["generated"])
        w = int(float(r["windows"]))
        assert r["build"] == e["build"] and w == int(e["windows"])
        assert int(r["prompt"]) == k * 1024 and int(r["image"]) == 1024
        assert r["finish"] == "stop" and r["checks"] == r["total"]
        assert all(r[c] == "True" for c in ("ids_exact", "answer_exact", "route_totals_match"))
        assert r["generated"] == ref["generated"] and int(r["equal_tokens"]) == n
        close(float(r["prefill_tps"]), k * 1024 / float(r["prefill_s"]))
        close(float(r["decode_tps"]), (n - 1) / float(r["decode_s"]))
        close(float(r["window_ms"]), 1000 * float(r["decode_s"]) / w)
        close(float(r["proposed"]), w * 7)
        close(float(r["accepted_pct"]), 100 * float(r["accepted"]) / (7 * w))
        counts = [int(e[f"pos{i}"]) for i in range(1, 8)]
        assert counts == sorted(counts, reverse=True)
        assert sum(counts) == int(e["accepted"]) == float(r["accepted"])
        assert all(e[c] == edges[0][c] for c in e if c != "build")
    t, y = avg(test, "window_ms"), (int(ref["generated"]) - 1) / int(float(ref["windows"]))
    pp, dec = avg(test, "prefill_tps"), avg(test, "decode_tps")
    print(f"{k}K  prefill {pp:.1f} ({100*(pp/float(ref['prefill_tps'])-1):+.2f}%)  "
          f"decode {dec:.2f} ({100*(dec/float(ref['decode_tps'])-1):+.2f}%)  "
          f"K7 {float(ref['accepted_pct']):.3f}%  {t:.4f} ms  {y:.4f} tokens/window")
    for goal in (220, 240, 250):
        print(f"  {goal} tok/s: save {t-1000*y/goal:+.4f} ms or gain "
              f"{100*(goal*t/1000-y)/7:+.3f} pp at constant terminal correction")
    return sum(int(r["equal_tokens"]) for r in test)


def trace(k, rank, prefix):
    key = dict(k=k, rank=rank)
    row, = read(prefix + "steady", **key)
    groups = read(prefix + "groups", **key)
    def val(c):
        return float(row[c])
    close(sum(float(x["gross_ms"]) for x in groups), val("kernel_sum"))
    close(sum(float(x["sole_ms"]) for x in groups) + val("idle") + val("concurrent"), val("window"))
    close(sum(val(c) for c in row if c.startswith("gap_") and not c.endswith("count")), val("idle"))
    regions = "HC PLE GDN QSA MoE tail verify DFlash commit TP cache setup candidates"
    close(sum(val(c) for c in regions.split()), val("window"))
    if prefix:
        return
    times = read("windows", **key)
    offsets, = read("offsets", **key)
    assert len(times) == int(row["windows"]) == int(offsets["windows"])
    assert int(offsets["chains"]) == 10 * len(times) and float(offsets["calls_per_window"]) == 240
    assert float(offsets["busy_ms"]) <= float(offsets["span_ms"]) <= val("QSA")
    close(avg(times, "ms"), val("window"))
    close(avg(times, "kernels"), val("kernels"))
    for c, exp in (("moe_calls", 40), ("qsa_calls", 10), ("tp_calls", 93)):
        assert all(int(x[c]) == exp for x in times)
    times = [float(t["ms"]) for t in times]
    q = statistics.quantiles(times, n=100, method="inclusive")
    print(f"  TP{rank} CUPTI n={len(times)} p50/p95/p99 {q[49]:.3f}/{q[94]:.3f}/{q[98]:.3f} ms")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation is enabled")
    matched = 0
    for k in LENGTHS:
        matched += clean(k)
        for rank in (0, 1):
            trace(k, rank, "h_")
            trace(k, rank, "")
    assert matched == 7146
    assert all(int(r["diff_bytes"]) == 0 for r in read("qsa_events"))
    cold, repeat, followup = read("apc")
    assert int(cold["cached"]) == 0 and cold["generated"] == repeat["generated"]
    assert all(int(r["cached"]) == 129024 for r in (repeat, followup))
    for r in (cold, repeat, followup):
        assert int(r["proposed"]) == 7 * int(float(r["windows"])) and int(r["preemptions"]) == 0
        print(f"{r['case']}: {(int(r['generated'])-1)/float(r['decode_s']):.2f} tok/s  "
              f"{100*int(r['accepted'])/int(r['proposed']):.2f}%  "
              f"{1000*float(r['decode_s'])/int(r['windows']):.3f} ms")
    print("Validated aggregate data,", matched, "reported matching H5 token positions.")
