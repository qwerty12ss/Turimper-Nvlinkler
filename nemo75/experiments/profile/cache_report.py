"""Check and aggregate the per-request counters from live.py, weighted by events."""

import json
from pathlib import Path
import sys


def report(path):
    rows = json.loads(path.read_text())
    assert rows
    baseline = {}
    if path.stem == "cli_cache_512":
        previous = json.loads(path.with_name("cli_512_code.json").read_text())
        baseline = {r["prompt_hash"]: r["cold"]["sha256"] for r in previous}
    for pair in rows:
        cold, warm = pair["cold"], pair["warm"]
        assert cold["sha256"] == warm["sha256"]
        assert cold["cached"] == 0 and warm["cached"] == pair["length"]
        status = pair["status"]
        assert status["context"] == 524288 and status["auto_slots"] and status["mtp"]
        if baseline:
            assert cold["sha256"] == baseline[pair["prompt_hash"]]
        if path.stem == "cli_cache_short":
            assert cold["matrix_checked"] and warm["matrix_checked"]
    for mode in ("cold", "warm"):
        samples = [pair[mode] for pair in rows]
        for r in samples:
            assert r["prefix_reuse_pct"] == (100 if mode == "warm" else 0)
            w, p, a = r["windows"], r["proposals"], r["accepted"]
            tail = r["output_tokens"] - 1 - w - a
            assert tail in (0, 1)
            assert w <= p <= 2 * w and 0 <= a <= p
            # One mandatory row and every proposed row, plus any final single step.
            assert r["expert_requests"] == 28 * 10 * (w + p + tail)
            hits, refs = r["expert_hits"], r["expert_requests"]
            assert 0 <= r["expert_promotions"] <= r["expert_loads"] <= refs - hits
            assert r["expert_hit_pct"] == round(100 * hits / refs, 3)
            assert r["mtp_acceptance_pct"] == round(100 * a / p, 3)
            assert r["mtp_tokens_per_window"] == round(1 + a / w, 4)
            assert 0 < r["mtp_window_ms"] * w <= r["decode_ms"] + w * 0.00005 + 0.001

        def total(field):
            return sum(r[field] for r in samples)

        def fraction(num, den):
            return f"{total(num)}/{total(den)} ({100 * total(num) / total(den):.3f}%)"

        windows = total("windows")
        ms = sum(r["mtp_window_ms"] * r["windows"] for r in samples)
        tokens = total("output_tokens") - len(samples)
        print(path.stem, mode, len(samples), "requests")
        print(
            "  VRAM",
            fraction("expert_hits", "expert_requests"),
            "loads",
            total("expert_loads"),
        )
        print(
            "  MTP",
            fraction("accepted", "proposals"),
            windows,
            "windows",
            f"{ms / windows:.3f} ms, {1 + total('accepted') / windows:.3f} tokens/window",
        )
        print(
            f"  {1000 * tokens / total('decode_ms'):.2f} tok/s, mean TTFT {total('ttft_ms') / len(samples):.3f} ms"
        )


if __name__ == "__main__":
    for filename in sys.argv[1:] or ["cli_cache_short.json", "cli_cache_512.json"]:
        report(Path(__file__).parent / filename)
