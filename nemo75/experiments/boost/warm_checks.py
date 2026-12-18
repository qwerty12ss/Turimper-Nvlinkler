"""Small changes to the previously verified 520192-token Python input."""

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
    context_question,
)


def check(s=None, depths=(5, 0, 1, 2, 3, 4)):
    if s is None:
        s = Session.__new__(Session)
        s.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    text, _ = context_question(s, root, 520192, 3, 0.45)
    data = []
    saved = json.loads((lab / "edits_tail.json").read_text())
    for i, suffix in enumerate(
        ("", " x", " x y", " x z z", " x y z " * 20, " x y z " * 50)
    ):
        calls = []
        for d in depths:
            r = local(
                dict(
                    op="ask",
                    text=text + suffix,
                    reuse=True,
                    limit=96,
                    mtp_depth=d or 0,
                    mtp_policy="cost",
                )
            )
            del r["text"]
            ref = saved[i]["control"]
            assert r["input_tokens"] == ref["input_tokens"]
            assert r["sha256"] == ref["sha256"]
            if calls:
                assert r["cached"] == r["input_tokens"]
            if i > 0:
                assert r["cached"] >= 519900
            calls.append(r)
        data.append(dict(suffix=len(suffix), runs=calls))
        (lab / "service_warm.json").write_text(json.dumps(data, indent=2))
        r = calls[0]
        print(
            time.strftime("%T"),
            "edit",
            i,
            r["input_tokens"],
            r["cached"],
            r["ttft_ms"],
            r["sha256"][:9],
            flush=True,
        )


if __name__ == "__main__":
    check()
