"""SM75 batched prefill. The final prompt position goes through native decode."""

import torch
from engine import SHAPE, SPLIT, D
from batch.group import library, call, organize, grouped
from batch.stable import product

FP = torch.float32
HP = torch.float16


def mm(x, w):
    upper = getattr(w, "upper", None)
    if upper is None:
        return product(x, w.T, out_dtype=FP)
    if hasattr(w, "original_shape"):
        from decode.compact import join

        return product(x, join(w).T, out_dtype=FP)
    if getattr(w, "gather_shards", True):
        workspace = getattr(w, "workspace", None)
        if workspace is None:
            whole = torch.cat([w, upper.to(w.device, non_blocking=True)])
        else:
            whole = workspace[: w.numel() * 2].view(-1, w.shape[1])
            stripe = getattr(w, "stripe", 0)
            if stripe:
                size = whole.numel() // D
                view = (
                    whole.view(size // 16, 2, 8, D)
                    if stripe == 11
                    else whole.view(D, size // 16, 2, 8)
                )
                lo, hi = view.unbind(1 if stripe == 11 else 2)
                lo.copy_(w.view_as(lo))
                hi.copy_(upper.view_as(hi), non_blocking=True)
            else:
                whole[: len(w)].copy_(w)
                whole[len(w) :].copy_(upper, non_blocking=True)
        return product(x, whole.T, out_dtype=FP)
    other = x.to(upper.device, non_blocking=True)
    lo = product(x, w.T, out_dtype=FP)
    hi = product(other, upper.T, out_dtype=FP).to(x.device, non_blocking=True)
    return torch.cat([lo, hi], dim=1)


def gdp(mix, filt, decay, norm, cache, rec):
    rows = len(mix)

    def temp(n, t=FP):
        return torch.empty((rows, n), device=mix.device, dtype=t)

    result = temp(1536, HP)
    call(
        library("mix").gdp,
        rows,
        mix,
        filt,
        decay,
        norm,
        cache,
        rec,
        temp(16896),
        temp(1536),
        result,
    )
    return result


def attention(z, cache, pos):
    n = len(z)
    total = pos + n
    assert total <= 2048
    buf = cache.view(-1, 512)
    buf[pos:total].copy_(z[:, 4096:])
    q = z[:, :4096].view(n, 16, 256).half().transpose(0, 1)
    k, v = buf[:total].half().split(256, dim=1)
    scores = torch.bmm(q, k.T.expand(16, 256, total), out_dtype=FP)
    j = torch.arange(total, device=z.device)
    scores.mul_(1 / 16).masked_fill_(j[None, :] > j[pos:, None], -torch.inf)
    p = scores.softmax(-1, dtype=HP)
    return torch.bmm(p, v.expand(16, total, 256)).transpose(0, 1).reshape(n, 4096)


def prefill(
    m,
    tokens,
    mode=0,
    stages=None,
    groupname="divide",
    batchsize=4096,
    snapshots=None,
    return_hidden=False,
):
    if not tokens:
        return
    if len(tokens) > batchsize:
        assert not return_hidden
        for i in range(0, len(tokens), batchsize):
            prefill(
                m,
                tokens[i : i + batchsize],
                mode,
                stages,
                groupname,
                batchsize,
                snapshots,
            )
        return
    n = len(tokens)
    assert n > 0 and (m.pos + n <= 2048 or hasattr(m, "indices"))
    lib = library("mix")
    if not hasattr(m, "experts_streams"):
        m.experts_streams = [torch.cuda.Stream(device=d) for d in [0, 1]]
    wide = (
        m.emb[torch.tensor(tokens)]
        .to(0)
        .float()[:, None, :]
        .expand(n, 3, D)
        .contiguous()
    )
    base = 0
    if groupname == "ahead":
        from batch.ahead import Ahead

        ahead = Ahead(m)
        groupname = "divide"
    else:
        ahead = None
    gather = None
    if getattr(m, "gather_blocks", -1) >= 0:
        from batch.gather import Gather

        gather = Gather(m, m.gather_blocks, n)
    try:
        for i, kind in enumerate(SHAPE):
            if kind == "E":
                continue
            d = int(i >= SPLIT)
            with torch.cuda.device(d):
                wide = wide.to(d, non_blocking=True)
                params = m.refs[base : base + 21]
                base += 21
                layer(m, wide, params, i, d, mode, stages, groupname, snapshots, gather)
                if ahead and i in m.banks:
                    ahead.advance(i)
        m.pos += n
        m.lib.restore(m.pos)
    finally:
        if ahead:
            ahead.finish()
        if gather:
            gather.close()
    if return_hidden:
        with torch.cuda.device(1):
            out = torch.empty((n, D), dtype=HP, device=1)
            call(lib.batch_read, n, wide, m.final, m.norm, out)
            return out.float().to(0)


def layer(m, wide, params, i, d, mode, stages, groupname, snapshots, gather=None):
    dense = gather.mm if gather else mm
    n = wide.shape[0]
    (
        ar,
        an,
        fr,
        fn,
        sr,
        sn,
        qkv,
        o,
        conv,
        decay,
        on,
        w1,
        w2,
        router,
        down,
        up,
        bias,
        ln,
        cache,
        rec,
        hist,
    ) = params
    main = torch.cuda.current_stream(d)
    lib = library("mix")

    def read(r, norm):
        x = torch.empty((n, D), device=d, dtype=HP)
        call(lib.batch_read, n, wide, r, norm, x)
        return x

    def write(r, y, z=None):
        call(lib.batch_write, n, wide, r, y, z)

    def stamp(tag, stream=main):
        if stages is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record(stream)
            stages.append((i, tag, stream.device.index, e))

    stamp("begin")
    if router is not None:
        x = read(sr, sn)
        p = mm(x, router).sigmoid_()
        ids = (p + bias).topk(10, sorted=False).indices
        prob = p.gather(1, ids)
        prob.mul_(3.16 / prob.sum(1, keepdim=True))
        latent = mm(x, down).half()
        parts = organize(ids)
        hist.add_(parts[0].diff())
        off = parts[0].cpu() if groupname in ("divide", "dma") else None
        stamp("routing")
        pipelined = getattr(m, "pipelined", False)
        if pipelined:
            from batch.waves import simultaneous

            local, remote_copy, done = simultaneous(
                m, i, d, parts, prob, latent, off, mode
            )
        else:
            peer = 1 - d
            streams = m.experts_streams
            # Copy only compact metadata, gates and latent activations to peer.
            with torch.cuda.stream(streams[d]):
                streams[d].wait_stream(main)
                remote = [a.to(peer, non_blocking=True) for a in (*parts, prob, latent)]
            with torch.cuda.stream(streams[peer]):
                streams[peer].wait_stream(streams[d])
                stamp("peer_start", streams[peer])
                remote_y = grouped(
                    m.banks[i][peer],
                    remote[:3],
                    remote[3],
                    remote[4],
                    mode,
                    name=groupname,
                    host_offsets=off,
                )
                stamp("peer_end", streams[peer])
            with torch.cuda.stream(streams[d]):
                stamp("local_start", streams[d])
                local = grouped(
                    m.banks[i][d],
                    parts,
                    prob,
                    latent,
                    mode,
                    name=groupname,
                    host_offsets=off,
                )
                stamp("local_end", streams[d])

    if ar is not None:
        x = read(ar, an)
        z = dense(x, qkv)
        stamp("qkv")
        if conv is not None:
            cuts = [p for p in (snapshots or {}) if m.pos < p <= m.pos + n]
            if not cuts:
                value = gdp(z, conv, decay, on, cache, rec)
            else:
                start = 0
                spans = []
                for pos in cuts:
                    end = pos - m.pos
                    spans.append(gdp(z[start:end], conv, decay, on, cache, rec))
                    snapshots[pos][i] = (cache.clone(), rec.clone())
                    start = end
                if start < n:
                    spans.append(gdp(z[start:], conv, decay, on, cache, rec))
                value = torch.cat(spans, dim=0)
            stamp("gdp")
        else:
            value = (
                m.indices[i].forward(x, z, m.pos)
                if hasattr(m, "indices")
                else attention(z, cache, m.pos)
            )
            stamp("mqa")
        del z
        write(ar, dense(value, o))
        stamp("output")
    if fr is not None:
        x = read(fr, fn)
        mid = dense(x, w1)
        h = torch.empty_like(mid, dtype=HP)
        call(lib.activation, mid.numel(), mid, h)
        shared = dense(h, w2)
        stamp("shared")
        extra = None
        if router is not None:
            if pipelined:
                main.wait_stream(done)
                stamp("wait")
            else:
                main.wait_stream(streams[peer])
                main.wait_stream(streams[d])
                stamp("wait")
                remote_copy = remote_y.to(d, non_blocking=True)
            mixed = torch.empty_like(latent)
            call(lib.combine, n, local, remote_copy, ln, mixed)
            extra = mm(mixed, up)
            if not pipelined:
                # Ensure side-stream storage cannot be recycled until main finishes.
                streams[d].wait_stream(main)
                streams[peer].wait_stream(main)
                torch.cuda.current_stream(peer).wait_stream(streams[peer])
                if getattr(m, "promote", False):
                    from batch.promote import promote

                    promote(m, i, ids, off)
                    main.wait_stream(streams[peer])
                    main.wait_stream(streams[d])
            stamp("up")
        write(fr, shared, extra)
        stamp("end")
