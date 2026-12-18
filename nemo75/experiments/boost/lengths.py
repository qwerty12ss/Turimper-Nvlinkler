"""Measure short cold TTFT without the transition from a half-million-token KV."""

import json
from pathlib import Path
import sys
import time

lab = Path(__file__).resolve().parent
root = lab.parents[1]
sys.path.insert(0, str(root))
from experiments.draft.schedule import (
    local,
    Session,
    MistralTokenizer,
    DEFAULT,
    NEW,
    HOLDOUT,
    fixed_input,
)


def check():
    NEW[:] = HOLDOUT
    s = Session.__new__(Session)
    s.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    results = []
    sizes = (256, 512, 768, 1024, 1280, 1536, 2048, 3072, 3840, 4096)
    for i, step in [(1, 1), (2, -1)]:
        for n in sizes[::step]:
            text = fixed_input(s, root, i, n)
            calls = []
            for depth in (0, 5):
                r = local(
                    dict(
                        op="ask",
                        text=text,
                        refresh=not depth,
                        reuse=bool(depth),
                        limit=32,
                        mtp_depth=depth,
                        mtp_policy="cost",
                    )
                )
                del r["text"]
                assert r["input_tokens"] == n and r["cached"] == (n if depth else 0)
                calls.append(r)
            cold, warm = calls
            assert cold["sha256"] == warm["sha256"]
            results.append(dict(id=i, n=n, cold=cold, warm=warm))
            (lab / "lengths.json").write_text(json.dumps(results, indent=2))
            print(
                time.strftime("%T"),
                "prefix",
                i,
                n,
                cold["ttft_ms"],
                warm["ttft_ms"],
                flush=True,
            )
    data = []
    for n in sizes:
        cases = [r for r in results if r["n"] == n]
        cold = [x["cold"]["ttft_ms"] for x in cases]
        warm = [x["warm"]["ttft_ms"] for x in cases]
        rate = round(2000 * n / sum(cold), 2)
        print(n, cold, warm, rate, flush=True)
        data.append(dict(n=n, cold_ms=cold, warm_ms=warm, cold_tps=rate))
    (lab / "lengths_summary.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    check()
