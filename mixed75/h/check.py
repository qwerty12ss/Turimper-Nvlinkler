"""Cross-check the published aggregate data without a GPU or a model."""
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results"


def read(name, n):
    with (ROOT / (name + ".csv")).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n, (name, len(rows), n)
    return rows


def verify():
    free = read("free", 12)
    summary = read("summary", 6)
    coverage = read("coverage", 120)
    scores = read("accuracy", 18)
    paired = read("paired", 6)
    stages = read("stages", 6)
    kernels = read("kernels", 6)
    assert all(int(r["bad"]) == 0 and float(r["rms"]) == float(r["max_abs"]) == 0 for r in coverage)
    assert all(int(r["wins"]) == int(r["pairs"]) == 20 for r in paired)
    for k in ("128", "256", "512"):
        for arm in "gh":
            rows = [r for r in free if r["k"] == k and r["lab"].startswith(arm)]
            assert len(rows) == 2
            result, = [r for r in summary if r["k"] == k and r["arm"] == arm]
            for r in rows:
                assert int(r["input"]) == int(k) * 1024
                assert int(r["offered"]) == 7 * int(r["steps"])
                assert int(r["accepted"]) + int(r["steps"]) == int(r["gen"]) - 1
                assert isclose(float(r["dec"]) * float(r["ms"]), 1000 * float(r["out_step"]))
                assert isclose(100 * int(r["accepted"]) / int(r["offered"]), float(r["accept_pct"]))
            for field in ("pp", "dec", "ms", "accept_pct", "slow"):
                assert isclose(mean(float(r[field]) for r in rows), float(result[field]))
        pairs = [r for r in scores if r["k"] == k]
        assert {r["pair"] for r in pairs} == {"g_gx","h_hx","g_h","gx_hx","g_hx","gx_h"}
        assert all(isfinite(float(r["kl"])) and float(r["kl"]) > 0 for r in pairs)
        for rank in ("0", "1"):
            def select(rows):
                return [r for r in rows if r["k"] == k and r["rank"] == rank]
            a, = select(stages)
            b, = select(kernels)
            assert int(a["intervals"]) == 79 and int(b["intervals"]) == 78
            rest = sum(float(a[n]) for n in "moe cache gdn qsa verify draft candidate tp other".split())
            assert abs(float(a["rest"]) - rest) < 0.00015
            assert abs(rest + float(a["hc"]) - float(a["elapsed"])) < 0.00015
            shadow = [r for r in select(coverage) if r["phase"] == "shadow"]
            logits, = [r for r in shadow if r["stage"] == "logits"]
            assert int(logits["elements"]) == 124160 * 8 * int(logits["windows"])
            for r in shadow:
                factor = {"injection":160, "logits":1, "head_input":1}.get(r["stage"],81)
                assert int(r["calls"]) == factor * int(r["windows"])
        print(k + "K verified")


if __name__ == "__main__":
    verify()
