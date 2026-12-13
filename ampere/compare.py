"""Recompute the published SM86 ratios using the original SM75 B medians."""
from csv import DictReader
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(DictReader(file))


def comparison():
    baseline = rows(HERE.parent / "experiments" / "repeat.csv")
    for row in rows(HERE / "measurements.csv"):
        k = int(row["k"])
        if (int(row["prompt"]) != k * 1024 or int(row["image"]) != 1024
                or int(row["generated"]) < 2 or row["finish"] != "stop"):
            raise ValueError(f"Incomplete sample {row}")
        old = [r for r in baseline if r["k"] == row["k"] and r["task"] == row["task"]
               and r["arm"] == "B"]
        label = f'{row["profile"]} {k}K {row["task"]}'
        decode = float(row["decode_tps"])
        prefill = float(row["prefill_tps"])
        if not old and k == 128:
            print(f"{label} {prefill:.0f}/{decode:.1f}, no matched SM75 run")
            continue
        if len(old) != 3:
            raise ValueError(f"Expected three SM75 runs for {label}")
        pp = median(float(r["prefill_tps"]) for r in old)
        tg = median(float(r["decode_tps"]) for r in old)
        print(f"{label} {prefill:.0f}/{decode:.1f} vs {pp:.0f}/{tg:.1f} "
              f"prefill {prefill/pp:.2f}x, decode {decode/tg:.2f}x, 2x goal {2*tg:.1f}")


if __name__ == "__main__":
    comparison()
