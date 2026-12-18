"""Public CLI, uninterrupted service, no direct placement or VRAM intervention."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from service import Session, MistralTokenizer, DEFAULT
from engine import STATE
from experiments.profile.integrated import fixed_input, NEW
from experiments.profile.generalization import HOLDOUT
from experiments.long.variety import context_question

cli = root.parent / "turimper"


def request(text, limit=None, refresh=False):
    cmd = [cli, "ask", "nano", "-", "--refresh" if refresh else "--reuse"]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    t0 = time.perf_counter()
    res = sp.run(cmd, text=True, input=text, capture_output=True, timeout=900)
    if res.returncode:
        raise RuntimeError(res.stderr)
    r = json.loads(res.stdout)
    r["wall_ms"] = round(1000 * (time.perf_counter() - t0), 3)
    r["prefill_tps"] = round(1000 * (r["input_tokens"] - r["cached"]) / r["ttft_ms"], 2)
    return r


def exercise(tag, inputs, indices, full=False, reverse=False, only_cold=False):
    NEW[:] = HOLDOUT
    session = Session.__new__(Session)
    session.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    rows = []
    controls = {}
    if full:
        comparison = root / "experiments/long/assorted.json"
        if comparison.exists():
            controls = {
                x["prompt_hash"]: x["direct"]
                for x in json.loads(comparison.read_text())
            }
    for n in inputs:
        file = Path(__file__).with_name("matrix" + str(n) + ".json")
        previous = json.loads(file.read_text()) if file.exists() and not full else []
        ids = list(indices)
        if reverse:
            ids.reverse()
        for i in ids:
            if full:
                pos = (0.02, 0.16, 0.29, 0.45, 0.56, 0.67, 0.78, 0.96)[i]
                text, key = context_question(session, root, n, i, pos)
                limit = None
            else:
                text = fixed_input(session, root, i, n)
                limit = 512
            row = dict(
                id=i, length=n, prompt_hash=hashlib.sha256(text.encode()).hexdigest()
            )
            print("input", n, i, time.strftime("%T"), flush=True)
            for mode in ["cold"] if only_cold else ["cold", "warm"]:
                r = request(text, limit, refresh=mode == "cold")
                assert r["input_tokens"] == n
                if mode == "warm":
                    assert r["cached"] == n
                    assert row["cold"]["sha256"] == r["sha256"]
                else:
                    assert not r["cached"], (n, i, r["cached"])
                visible = r.pop("text")
                r["visible_chars"] = len(visible)
                if full:
                    r["keyword"] = key.replace("ё", "е") in visible.casefold().replace(
                        "ё", "е"
                    )
                    old = controls.get(row["prompt_hash"])
                    if old and old["finish"] == "eos":
                        assert old["sha256"] == r["sha256"]
                        r["direct_checked"] = True
                    if mode == "cold":
                        # Only final text of synthetic review questions, local to this host.
                        dest = STATE / "prof" / "examples"
                        dest.mkdir(mode=0o700, parents=True, exist_ok=True)
                        (dest / f"{n}-{i}.txt").write_text(visible)
                        r["visible_sha256"] = hashlib.sha256(
                            visible.encode()
                        ).hexdigest()
                for old in previous:
                    if row["prompt_hash"] == old["prompt_hash"]:
                        assert r["sha256"] == old["cold"]["sha256"]
                        r["matrix_checked"] = True
                row[mode] = r
                print(
                    "cli",
                    mode,
                    n,
                    i,
                    r["cached"],
                    r["ttft_ms"],
                    r["prefill_tps"],
                    r["output_tokens"],
                    r["visible_chars"],
                    r.get("keyword"),
                    r["decode_tps"],
                    r["sha256"][:7],
                    flush=True,
                )
            row["status"] = json.loads(
                sp.check_output([cli, "status", "nano"], text=True)
            )
            rows.append(row)
            file_out = Path(__file__).with_name(tag + ".json")
            file_out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("n", nargs="+", type=int)
    p.add_argument("--ids", nargs="+", type=int, default=list(range(8)))
    p.add_argument(
        "--full",
        action="store_true",
        help="Use embedded questions and default output budget",
    )
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--only-cold", action="store_true")
    args = p.parse_args()
    exercise(args.tag, args.n, args.ids, args.full, args.reverse, args.only_cold)
