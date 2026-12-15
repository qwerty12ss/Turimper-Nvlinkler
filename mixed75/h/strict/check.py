"""Recompute the H-strict tables with the standard library only."""
import csv
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "results"


def read(name, count):
    with (DATA / (name + ".csv")).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == count
    return rows


def total(rows, field):
    return sum(int(r[field] or 0) for r in rows)


def acceptance(r):
    return 100 * int(r["accepted"]) / int(r["offered"])


def verify():
    repeat = read("repeat", 11)
    fixed = [r for r in repeat if r["same_tokens"] == "1"]
    assert {int(r["prompt"]) for r in fixed} == {131072, 262144, 524288}
    for r in fixed:
        assert r["completion_a"] == r["completion_b"] == r["common"]
        assert r["equal_last64"] == r["same_steps"] == r["same_text"] == "1"
        assert int(r["logits_different"]) == 0 and float(r["KL_first"]) == 0
    prefix = read("prefix", 6)
    assert any(r["k"] == "256" and int(r["cached"]) > 0 and r["vs_first"] == "0" for r in prefix)
    rejected = read("excluded", 2)
    assert {r["finish"] for r in rejected} == {"cycle", "stop"}
    free = read("free", 46)
    by_arm = {arm: {(r["k"], r["task"]): r for r in free if r["arm"] == arm}
              for arm in ("H", "H8")}
    assert by_arm["H"].keys() == by_arm["H8"].keys() and len(by_arm["H"]) == 23
    for r in free:
        assert int(r["prompt"]) == int(r["k"]) * 1024 and int(r["image"]) == 1024
        assert int(r["windows"]) * 7 == int(r["offered"])
        assert 0 <= int(r["accepted"]) <= int(r["offered"])
        assert 0 <= int(r["score"] or 0) <= int(r["possible"] or 0)
    print("context arm n mean_pct pooled_pct prefill_tps decode_tps window_ms checks")
    for k in ("128", "256", "512", None):
        for arm, table in by_arm.items():
            runs = [r for r in table.values() if k is None or r["k"] == k]
            pp = sum(float(r["prefill_s"]) for r in runs)
            dt = sum(float(r["decode_s"]) for r in runs)
            print(k or "all", arm, len(runs), f"{mean(map(acceptance, runs)):.2f}",
                  f"{100 * total(runs, 'accepted') / total(runs, 'offered'):.2f}",
                  f"{total(runs, 'prompt') / pp:.0f}",
                  f"{(total(runs, 'generated') - len(runs)) / dt:.1f}",
                  f"{1000 * dt / total(runs, 'windows'):.2f}",
                  f"{total(runs, 'score')}/{total(runs, 'possible')}")
    pairs = [(r, by_arm["H8"][key]) for key, r in by_arm["H"].items()]
    print("H8 acceptance wins", sum(acceptance(b) > acceptance(a) for a, b in pairs))
    print("H shorter windows", sum(float(a["decode_s"]) / int(a["windows"]) <
                                   float(b["decode_s"]) / int(b["windows"]) for a, b in pairs))
    paired = read("paired", 8)
    for r in paired:
        assert 0 < int(r["starts"]) <= int(r["positions"])
        assert int(r["same_target"]) <= int(r["positions"])
        if r["history"] in by_arm:
            a = by_arm[r["history"]][r["k"], r["task"]]
            assert a["accepted"] == r["start_" + r["history"]] and a["windows"] == r["starts"]
    for field, column in (("positions", "accepted_"), ("starts", "start_")):
        n = total(paired, field)
        print(field, n, *(f"{100 * total(paired, column + arm) / (7*n):.3f}%"
                          for arm in ("H", "H8")))
    print("Target agreement", total(paired, "same_target"), "/", total(paired, "positions"))


if __name__ == "__main__":
    verify()
