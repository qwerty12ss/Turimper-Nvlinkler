"""Revisit the short speed workloads using the service's normal output limit."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from live import (
    request,
    root,
    Session,
    MistralTokenizer,
    DEFAULT,
    NEW,
    HOLDOUT,
    fixed_input,
)
from engine import STATE


def run(sizes, deadline):
    session = Session.__new__(Session)
    session.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    NEW[:] = HOLDOUT
    controls = json.loads(Path(__file__).with_name("cli_matrix.json").read_text())
    rows = []
    for n in sizes:
        cases = [r for r in controls if r["length"] == n]
        assert len(cases) == 8
        for row in sorted(cases, key=lambda r: r["cold"]["visible_tokens"] > 0):
            if deadline and time.time() + 48 > deadline:
                print("time limit", n, time.strftime("%T"), flush=True)
                return
            i = row["id"]
            text = fixed_input(session, root, i, n)
            assert hashlib.sha256(text.encode()).hexdigest() == row["prompt_hash"]
            r = request(text, refresh=True)
            assert not r["cached"] and r["input_tokens"] == n
            visible = r.pop("text")
            if row["cold"]["finish"] == "eos":
                assert r["sha256"] == row["cold"]["sha256"]
            dest = STATE / "prof" / "examples"
            dest.mkdir(mode=0o700, parents=True, exist_ok=True)
            (dest / f"normal-{n}-{i}.txt").write_text(visible)
            r.update(
                id=i,
                prompt_hash=row["prompt_hash"],
                previous_visible=row["cold"]["visible_tokens"],
            )
            print(
                "normal",
                n,
                i,
                r["previous_visible"],
                r["visible_tokens"],
                r["reasoning_tokens"],
                r["output_tokens"],
                r["finish"],
                r["decode_tps"],
                time.strftime("%T"),
                flush=True,
            )
            rows.append(r)
            Path(__file__).with_name("cli_answers.json").write_text(
                json.dumps(rows, indent=2)
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sizes", nargs="+", type=int)
    p.add_argument("--deadline", type=int)
    a = p.parse_args()
    run(a.sizes, a.deadline)
