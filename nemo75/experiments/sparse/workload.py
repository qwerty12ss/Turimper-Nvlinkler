"""A/B whole prompts on one worker. Only the DSA score and selection path changes."""


def sparse_variants(session, configs):
    from batch.group import library

    old_call = bi.call
    rows = []

    def compare(op, *args):
        if op.__name__ == "batch_score" and tile:
            _, batch, first, stride, *data = args
            if stride >= 24576:
                return old_call(
                    library("extra_score").extra_score, 1, batch, first, stride, *data
                )
            if stride <= 16384:
                return old_call(op, 3, batch, first, stride, *data)
        if op.__name__ == "batch_select" and sample:
            batch, first, stride, *data = args
            if 24576 <= stride <= 131072:
                return old_call(library("sample").sample_select, 0, *args, None)
        return old_call(op, *args)

    try:
        bi.call = compare
        for n, tile, sample in configs:
            print("attention trial", n, tile, sample, time.strftime("%T"), flush=True)
            query = generate(session, here, n, 0.65, garden=True)
            session.prefix = None
            m.place(m.prefetch_profile)
            gold = json.loads(
                (here / "experiments/long/selector_bench.json").read_text()
            )
            ref = next(r for r in gold if r["length"] == n)
            for d in (0, 1):
                torch.cuda.reset_peak_memory_stats(d)
            r = session.ask(query, 512, reuse=True)
            r.pop("text")
            r.update(
                signature=signature_of_prefix(session),
                mem=memory_stats(),
                tile=tile,
                sample=sample,
                prefill_tps=round(n * 1000 / r["ttft_ms"], 2),
            )
            r["different"] = [
                k for k in ref["signature"] if r["signature"][k] != ref["signature"][k]
            ]
            if ref["sha256"] != r["sha256"]:
                r["different"].append("output")
            rows.append(r)
            (here / "experiments/sparse/workload.json").write_text(
                json.dumps(rows, indent=2)
            )
            print(
                "attention output",
                n,
                tile,
                sample,
                r["prefill_tps"],
                r["decode_tps"],
                r["different"],
                flush=True,
            )
            if r["different"]:
                break
    finally:
        bi.call = old_call
    return rows


kernel_variants = sparse_variants(
    session, [(130560, True, False), (130560, True, True), (261632, True, False)]
)
if any(x.endswith("resume_sparse.py") for x in sys.argv):
    assert len(kernel_variants) == 3 and not any(
        r["different"] for r in kernel_variants
    )
    trace_prefix(session, "current_long")
    from experiments.long.draft_window import evaluate_window

    wins = evaluate_window(
        session,
        here,
        "window_garden",
        [(0, 0), (512, 32), (1536, 64), (4096, 128), (16384, 256)],
        kernel_variants[-1]["sha256"],
        limit=512,
        trials=2,
    )
    if (
        max(r["tps"] for r in wins if r["size"])
        > min(r["tps"] for r in wins if r["size"] == 0) * 1.01
    ):
        from experiments.long.variety import context_question

        for i, part in ((0, 0.02), (3, 0.45)):
            text, _ = context_question(session, here, 261376, i, part)
            session.prefix = None
            m.place(m.prefetch_profile)
            target = session.ask(text, 768, reuse=True)
            old = json.loads((here / "experiments/long/assorted.json").read_text())
            ref = next(
                x["direct"]["sha256"]
                for x in old
                if x["id"] == i and x["length"] == 262144
            )
            assert target["sha256"] == ref
            evaluate_window(
                session,
                here,
                "window" + str(i),
                [(0, 0), (512, 32), (1536, 64), (4096, 128), (16384, 256)],
                ref,
                limit=768,
            )
    session.prefix = None
    for width in (2, 3):
        for base in (0, 2051):
            cache.before_prefill()
            check_win(m, v, n=width, base=base)
            cache.check(True)
