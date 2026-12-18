"""Restrict the proposal attention only. Keep full, unchanged target verification."""

from contextlib import contextmanager
import torch


@contextmanager
def smaller(draft, prompt, limit, budget, sink):
    # All rows preceding the first generated ID are prompt KV positions.
    end = prompt - 1
    if budget <= 0 or end <= budget:
        yield
        return
    assert 0 <= sink < budget
    skip = end - budget
    index = draft.index
    table = index.table.clone()
    keep = []
    for src in (index.kv, index.keys):
        dst = torch.empty(
            (budget + limit, src.shape[1]), device=src.device, dtype=src.dtype
        )
        if sink:
            dst[:sink].copy_(src[:sink])
        dst[sink:budget].copy_(src[skip + sink : end])
        keep.append(dst)

    def suggest(token, row, steps):
        pos = draft.m.pos - 1 - skip
        assert row <= pos and pos + steps < budget + limit
        error = draft.lib.propose(pos, token, row, steps)
        if error:
            raise RuntimeError(error.decode())

    index.table.copy_(torch.tensor([x.data_ptr() for x in keep], dtype=torch.int64))
    torch.cuda.synchronize(index.kv.device)
    draft.suggest = suggest
    try:
        yield
    finally:
        del draft.suggest
        torch.cuda.synchronize(index.kv.device)
        index.table.copy_(table)
        torch.cuda.synchronize(index.kv.device)


def evaluate_window(session, here, tag, controls, ref, limit=768, trials=1):
    import time, json, hashlib

    path = here / "experiments/long" / (tag + ".json")
    data = []
    prefix = session.prefix
    prompt = len(prefix.ids)
    m = session.model
    draft = session.spec.draft
    assert prompt + limit <= session.context
    for trial in range(trials):
        for size, sink in controls[:: 1 if trial % 2 == 0 else -1]:
            first, cached = session.prompt(prefix.ids, True, limit)
            assert cached == prompt
            out = [first]
            t = time.perf_counter()
            with smaller(draft, prompt, limit, size, sink):
                stats = session.decode(out, limit)
            seconds = time.perf_counter() - t
            checksum = hashlib.sha256(
                bytes(torch.tensor(out, dtype=torch.int32).numpy())
            ).hexdigest()
            if ref is None:
                assert not size
                ref = checksum
            assert checksum == ref, (size, sink, checksum, ref)
            r = dict(
                size=size,
                sink=sink,
                trial=trial,
                n=prompt,
                output=len(out),
                sha256=checksum,
                tps=round((len(out) - 1) / seconds, 3),
                seconds=seconds,
                **stats,
            )
            print("window", tag, size, sink, len(out), r["tps"], stats, flush=True)
            data.append(r)
            path.write_text(json.dumps(data, indent=2))
    return data
