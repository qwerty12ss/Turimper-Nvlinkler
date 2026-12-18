"""Public client long-prefix replay against previously recorded full-graph controls."""

from live import request, root, Session, MistralTokenizer, DEFAULT, context_question
from experiments.long.needle import generate
import hashlib
import time
import json
import argparse

folder = root / "experiments/long"


def compare(changes=True, cases=(), deadline=None):
    session = Session.__new__(Session)
    session.tok = MistralTokenizer.from_file(str(DEFAULT / "tekken.json"))
    rows = []

    def verify(tag, text, limit, ref, fresh):
        print("begin", tag, time.strftime("%T"), flush=True)
        r = request(text, limit, refresh=fresh)
        assert r["sha256"] == ref["sha256"]
        assert r["input_tokens"] == ref["input_tokens"]
        if fresh:
            assert r["cached"] == 0
        else:
            assert r["cached"] == ref["cached"]
        r["case"] = tag
        r["prompt_sha256"] = hashlib.sha256(text.encode()).hexdigest()
        r["visible_chars"] = len(r.pop("text"))
        rows.append(r)
        dest = "cli_edits.json" if changes else "cli_greedy.json"
        (folder / dest).write_text(json.dumps(rows, indent=2))
        print(
            "matched",
            tag,
            r["input_tokens"],
            r["cached"],
            r["ttft_ms"],
            r["decode_tps"],
            r["sha256"][:7],
            flush=True,
        )

    if changes:
        docs = json.loads((folder / "final262.json").read_text())
        full = generate(session, root, 261632, 0.65, garden=True)
        append = full + " Только одно слово."
        edit = append.replace("растёт барбарис.", "растёт ландыш.")
        assert edit != append
        for tag, text in [
            ("cold", full),
            ("exact", full),
            ("extend", append),
            ("repeat_extend", append),
            ("edit", edit),
            ("repeat_edit", edit),
        ]:
            verify(tag, text, 512 if text == full else 496, docs[tag], tag == "cold")

    controls = json.loads((folder / "assorted.json").read_text())
    for name in cases:
        cap, i = map(int, name.split("/"))
        # Skip work that cannot reasonably fit before a requested wall deadline.
        # Each pair includes one prefill and at most 2 x 768 returned IDs.
        if deadline and time.time() + cap / 2600 + 26 > deadline:
            print(
                "skip",
                name,
                "time remaining",
                round(deadline - time.time()),
                flush=True,
            )
            continue
        row = next(r for r in controls if r["length"] == cap and r["id"] == i)
        text, _ = context_question(session, root, cap - 768, i, row["position"])
        assert hashlib.sha256(text.encode()).hexdigest() == row["prompt_hash"]
        verify(name, text, 768, row["direct"], True)
        verify(name + "-repeat", text, 768, row["direct"], False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="*", help="context/task pairs, e.g. 262144/0")
    parser.add_argument(
        "--deadline", type=int, help="Unix time for the end of paired tests"
    )
    args = parser.parse_args()
    compare(not args.cases, args.cases, args.deadline)
