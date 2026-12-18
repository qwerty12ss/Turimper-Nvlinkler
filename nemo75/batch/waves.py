"""Two-stage pipeline. Each rank runs its own attention and
shared FFN while both TP halves of each routed layer remain in lockstep."""

import torch
from types import SimpleNamespace
from batch.group import library, call, grouped
from batch.gather import Gather
import batch.prefill as bp
from engine import SHAPE, SPLIT, D, L


def simultaneous(m, i, d, parts, prob, latent, off, mode):
    """Use only the two expert streams for peer transfers, leaving both
    device default streams independent until their respective merge."""
    peer = 1 - d
    main = torch.cuda.current_stream(d)
    streams = m.experts_streams
    send, recv = streams[d], streams[peer]
    remote_copy = torch.empty((len(latent), L), device=d, dtype=torch.float32)
    send.wait_stream(main)
    with torch.cuda.stream(recv), torch.cuda.stream(send):
        remote = [a.to(peer, non_blocking=True) for a in (*parts, prob, latent)]
    recv.wait_stream(send)
    with torch.cuda.stream(recv):
        remote_y = grouped(
            m.banks[i][peer],
            remote[:3],
            remote[3],
            remote[4],
            mode,
            name="divide",
            host_offsets=off,
        )
    with torch.cuda.stream(send):
        local = grouped(
            m.banks[i][d], parts, prob, latent, mode, name="divide", host_offsets=off
        )
    with torch.cuda.stream(send), torch.cuda.stream(recv):
        remote_copy.copy_(remote_y, non_blocking=True)
    # The tensors allocated on the default stream stay live until the wait
    # at merge. local belongs to a different allocator stream.
    local.record_stream(main)
    send.wait_stream(recv)
    return local, remote_copy, send


def wave(m, new, chunk=4096, cuts=None, emit=None, flip=0, stages=None):
    """Only complete chunks are passed here plus an optional final partial."""
    if not new:
        return
    if not hasattr(m, "experts_streams"):
        m.experts_streams = [torch.cuda.Stream(device=d) for d in (0, 1)]
    layers = [[], []]
    local = [SimpleNamespace(**vars(m), pipelined=True) for _ in range(2)]
    base = 0
    for i, k in enumerate(SHAPE):
        if k == "E":
            continue
        layers[int(i >= SPLIT)].append((i, m.refs[base : base + 21]))
        base += 21
    count = (len(new) + chunk - 1) // chunk
    cursor = m.pos
    wide = [None, None]
    for j in range(count + 1):
        if j < count:
            start = j * chunk
            tokens = new[start : start + chunk]
            wide[0] = (
                m.emb[torch.tensor(tokens)]
                .to(0)
                .float()[:, None, :]
                .expand(len(tokens), 3, D)
                .contiguous()
            )
            local[0].pos = cursor + start
        gather = Gather(m, m.gather_blocks)
        try:
            for k in range(max(map(len, layers))):
                order = (0, 1) if flip == 0 or flip == 2 and k % 2 == 0 else (1, 0)
                for d in order:
                    if wide[d] is None or k >= len(layers[d]):
                        continue
                    i, params = layers[d][k]
                    with torch.cuda.device(d):
                        bp.layer(
                            local[d],
                            wide[d],
                            params,
                            i,
                            d,
                            0,
                            stages,
                            "divide",
                            cuts,
                            gather,
                        )
        finally:
            gather.close()
        if wide[1] is not None:
            if emit is not None:
                with torch.cuda.device(1):
                    n = len(wide[1])
                    out = torch.empty((n, D), dtype=torch.half, device=1)
                    call(library("mix").batch_read, n, wide[1], m.final, m.norm, out)
                    emit(local[1].pos, out.float().to(0))
                    del out
            wide[1] = None
        if wide[0] is not None:
            wide[1] = wide[0].to(1, non_blocking=True)
            local[1].pos = local[0].pos
            wide[0] = None
    m.pos = cursor + len(new)
    m.lib.restore(m.pos)
