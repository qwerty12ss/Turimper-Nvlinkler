"""Interleave adaptive depth caps over the same cached prefix. Require greedy ID parity."""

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
from experiments.profile.integrated import fixed_input, NEW
from experiments.profile.generalization import HOLDOUT
from experiments.long.variety import context_question

cli = root.parent / "turimper"


def ask(text, depth, limit, fresh=False):
    cmd = [
        cli,
        "ask",
        "nano",
        "-",
        "--refresh" if fresh else "--reuse",
        "--limit",
        str(limit),
        "--mtp-depth",
        str(depth),
    ]
    r = json.loads(sp.check_output(cmd, text=True, input=text, timeout=900))
    del r["text"]
    assert r["mtp_depth"] == depth
    assert r["cached"] == (0 if fresh else r["input_tokens"])
    if depth:
        w, p, a = r["windows"], r["proposals"], r["accepted"]
        assert sum(r["mtp_proposed_at"]) == p and sum(r["mtp_accepted_at"]) == a
        assert w <= p <= w * depth and p <= r["mtp_generated"]
        assert r["mtp_proposed_at"][0] == w
        assert all(g <= t for g, t in zip(r["mtp_accepted_at"], r["mtp_proposed_at"]))
        tail = r["output_tokens"] - 1 - w - a
        assert tail in (0, 1)
        assert r["expert_requests"] == 280 * (w + p + tail)
    else:
        assert r["expert_requests"] == 280 * (r["output_tokens"] - 1)
    print(
        time.strftime("%T"),
        depth,
        r["output_tokens"],
        r.get("mtp_acceptance_pct"),
        r.get("mtp_window_ms"),
        r["decode_tps"],
        r.get("mtp_proposed_at"),
        r.get("mtp_accepted_at"),
        r["sha256"][:9],
        flush=True,
    )
    return r


def run(args):
    NEW[:] = HOLDOUT
    session = Session.__new__(Session)
    session.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    n = args.n
    limit = args.limit
    dest = Path(__file__).with_name(args.tag + ".json")
    data = []
    for i in args.ids:
        if n > 3840:
            text, _ = context_question(
                session, root, n, i, (0.02, 0.16, 0.29, 0.45, 0.56, 0.67, 0.78, 0.96)[i]
            )
        else:
            text = fixed_input(session, root, i, n)
        print(time.strftime("%T"), "input", i, n, limit, flush=True)
        row = dict(
            id=i,
            n=n,
            limit=limit,
            prompt_hash=hashlib.sha256(text.encode()).hexdigest(),
            runs=[],
        )
        data.append(row)
        row["direct"] = ask(text, 0, limit, True)
        assert row["direct"]["input_tokens"] == n
        dest.write_text(json.dumps(data, indent=2))
        caps = args.caps
        order = caps[i % len(caps) :] + caps[: i % len(caps)]
        for trial in range(args.repeats):
            for depth in order if trial % 2 == 0 else order[::-1]:
                r = ask(text, depth, limit)
                r["trial"] = trial
                row["runs"].append(r)
                dest.write_text(json.dumps(data, indent=2))
                assert r["sha256"] == row["direct"]["sha256"], (
                    i,
                    depth,
                    "greedy mismatch",
                )
        row["status"] = json.loads(sp.check_output([cli, "status", "nano"], text=True))
        dest.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("n", type=int)
    p.add_argument("limit", type=int)
    p.add_argument("--ids", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--caps", nargs="+", type=int, default=[2, 4, 5])
    run(p.parse_args())
