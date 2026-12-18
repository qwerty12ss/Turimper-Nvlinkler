"""Interleave Nano policies on the same prefix, compare every generated ID to greedy."""

import argparse
import hashlib
import json
import runpy
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from experiments.long.variety import context_question
from experiments.profile.generalization import HOLDOUT
from experiments.profile.integrated import NEW, fixed_input
from service import DEFAULT, MistralTokenizer, Session

local = runpy.run_path(str(root.parent / "turimper"))["local"]


def run(args):
    NEW[:] = HOLDOUT
    s = Session.__new__(Session)
    s.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    dest = Path(__file__).with_name(args.tag + ".json")
    rows = []
    for i in args.ids:
        run_case(args, i, s, rows, dest)


def run_case(args, i, s, rows, dest):
    n = args.n
    if n > 3840:
        text, _ = context_question(
            s, root, n, i, (0.02, 0.16, 0.29, 0.45, 0.56, 0.67, 0.78, 0.96)[i]
        )
    else:
        text = fixed_input(s, root, i, n)
    row = {
        "id": i,
        "n": n,
        "limit": args.limit,
        "prompt_hash": hashlib.sha256(text.encode()).hexdigest(),
        "runs": [],
    }
    rows.append(row)
    print(time.strftime("%T"), "begin", i, n, args.limit, flush=True)

    def request(depth=0, mode="margin", cut=None, mask=3, trial=0, profile=False):
        fresh = depth == 0 and not (args.cached or args.edited)
        default = args.default_check and depth == 5 and mode == "cost"
        r = local(
            {
                "op": "ask",
                "text": text,
                "refresh": fresh,
                "reuse": not fresh,
                "limit": args.limit,
                "mtp_depth": None if default else depth,
                "mtp_policy": None if default else mode,
                "mtp_cut": cut,
                "mtp_features": mask,
                "mtp_profile": profile,
            }
        )
        del r["text"]
        state = local({"op": "status"})
        r.update(
            cut=state["peer_index_rows"],
            mask=mask,
            trial=trial,
            free=state["free_MiB"],
        )
        assert r["input_tokens"] == n
        if depth == 0 and args.edited:
            assert 0 < r["cached"] < n
        else:
            assert r["cached"] == (0 if fresh else n)
        assert r["mtp_depth"] == depth
        if cut:
            assert r["cut"] == cut
        if depth:
            assert r["mtp_policy"] == mode
            if default:
                r["server_default"] = True
            w, p, a = r["windows"], r["proposals"], r["accepted"]
            assert p == sum(r["mtp_proposed_at"]) and a == sum(r["mtp_accepted_at"])
            assert w <= p <= w * depth and p <= r["mtp_generated"]
            tail = r["output_tokens"] - 1 - w - a
            assert tail in (0, 1) and r["expert_requests"] == 280 * (w + p + tail)
            if profile:
                assert len(r["mtp_profile"]) == w
            row["runs"].append(r)
        else:
            row["direct"] = r
        print(
            time.strftime("%T"),
            i,
            depth,
            mode,
            r["cut"],
            mask,
            r["output_tokens"],
            r.get("mtp_acceptance_pct"),
            r.get("mtp_window_ms"),
            r["decode_tps"],
            r["sha256"][:9],
            flush=True,
        )
        dest.write_text(json.dumps(rows, ensure_ascii=False))
        assert r["sha256"] == row["direct"]["sha256"], (
            i,
            depth,
            mode,
            "greedy mismatch",
        )

    request()
    if args.sweep:
        for j, cuts in enumerate(
            ((98304, 131072, 163840, 196608), (196608, 163840, 131072, 98304))
        ):
            for cut in cuts:
                request(2, cut=cut, trial=j, profile=True)
        for mask in [0, 1, 2, 3]:
            for d in [2, 5]:
                request(d, cut=196608, mask=mask, profile=True)
        for d in [3, 4]:
            request(d, cut=196608, profile=True)
    else:
        caps = args.caps
        order = caps[i % len(caps) :] + caps[: i % len(caps)]
        for j in range(args.repeats):
            for k in order if j % 2 == 0 else order[::-1]:
                request(
                    abs(k),
                    "cost" if k < 0 else "margin",
                    args.cut,
                    trial=j,
                    profile=args.profile,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("n", type=int)
    p.add_argument("limit", type=int)
    p.add_argument("--ids", nargs="+", type=int, default=list(range(8)))
    p.add_argument(
        "--caps",
        nargs="+",
        type=int,
        default=[2, 3, 4, 5, -2, -5],
        help="negative values use cost policy",
    )
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--cut", type=int)
    reuse = p.add_mutually_exclusive_group()
    reuse.add_argument("--cached", action="store_true")
    reuse.add_argument("--edited", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--sweep", action="store_true")
    p.add_argument(
        "--default-check",
        action="store_true",
        help="Omit overrides for cost/5 and assert the live defaults",
    )
    run(p.parse_args())
