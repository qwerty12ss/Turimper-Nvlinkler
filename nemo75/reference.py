"""Small independent PyTorch oracle. No custom kernels or graph replay."""

import torch
import torch.nn.functional as F


def unpack(data, scale, n, m):
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=data.device,
    )
    codes = torch.stack([data & 15, data >> 4], dim=-1).long()
    return (
        lut[codes].view(n, m // 32, 32)
        * torch.exp2(scale.reshape(n, m // 32, 1).float() - 127)
    ).reshape(n, m)


def rms(x, weight):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * weight


def activation(x):
    return (16 * torch.tanh(x / 16)).relu().square()


def block(streams, params, state):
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
        _,
        _,
        _,
    ) = params[:21]

    def read(r, n):
        return rms(r[:3] @ streams, n)

    def write(r, y):
        return streams * r[6:9, None] + y * r[3:6, None]

    shortcut = read(sr, sn) if sr is not None else None
    if ar is not None:
        z = qkv.float() @ read(ar, an)
        if conv is not None:
            inputs, gate, a, b = z.split([16896, 1536, 24, 72])
            history = state.setdefault("conv", torch.zeros_like(conv))
            history = state["conv"] = torch.cat(
                (history[:, 1:], inputs[:, None]), dim=1
            )
            q, k, v = F.silu((history * conv).sum(-1)).split([3072, 9216, 4608])

            def unit(x):
                return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1.0e-6)

            q = unit(q.view(24, 128))
            k = unit(k.view(24, 3, 128))
            v = v.view(24, 3, 64)
            beta = b.view(24, 3).sigmoid()
            g = torch.exp(-decay[:24] * F.softplus(a + decay[24:]))
            s = (
                state.get("s", torch.zeros(24, 128, 64, device=z.device))
                * g[:, None, None]
            )
            for j in range(3):
                key = k[:, j]
                err = v[:, j] - torch.einsum("bk,bkv->bv", key, s)
                s = s + torch.einsum("bk,bv->bkv", key, err * beta[:, j, None])
            state["s"] = s
            y = torch.einsum("bk,bkv->bv", q, s) / 128**0.5
            y = rms(y * F.silu(gate.reshape(24, 64)), on.view(24, 64))
        else:
            q, k, v = z.split([4096, 256, 256])
            state.setdefault("kv", []).append((k, v))
            keys, values = [torch.stack(t) for t in zip(*state["kv"])]
            y = (q.view(16, 256) @ keys.T / 16).softmax(-1) @ values
        streams = write(ar, o.float() @ y.flatten())
    if fr is not None:
        shared = w2.float() @ activation(w1.float() @ read(fr, fn))
        if shortcut is not None:
            x = down.float() @ shortcut
            p = (router.float() @ shortcut).sigmoid()
            ids = torch.argsort(p + bias, descending=True, stable=True)[:10]
            alpha = p[ids] * 3.16 / p[ids].sum()
            routed = 0
            for j, e in enumerate(ids.tolist()):
                for start in [21, 25]:
                    data, _, scales, _ = params[start : start + 4]
                    a, b = data[e].to(x.device)
                    sa, sb = scales[e].to(x.device)
                    hidden = activation(unpack(a, sa, 2048, 768) @ x)
                    routed = routed + alpha[j] * (unpack(b, sb, 768, 2048) @ hidden)
            shared = shared + up.float() @ rms(routed, ln)
        streams = write(fr, shared)
    return streams


@torch.inference_mode()
def compare_checkpoint(model, token=1):
    """Check all layers on a real BOS against CPU Torch without extra VRAM."""
    from engine import D, SHAPE

    model.reset()
    try:
        model.step(token)
        actual = model.logits.cpu()
    finally:
        model.reset()
    x = model.emb[token].float().expand(3, D)
    from decode.compact import cpu_half

    weights = iter(model.refs)
    for i, kind in enumerate(SHAPE):
        if kind == "E":
            continue
        params = [next(weights) for _ in range(21)]

        # Exclude mutable attention caches and route counters.
        def original(p):
            if p is None:
                return
            if not hasattr(p, "upper"):
                return p.cpu()
            stripe = getattr(p, "stripe", 0)
            lo, hi = cpu_half(p), cpu_half(p.upper)
            if not stripe:
                return torch.cat([lo, hi])
            n = lo.numel() * 2 // D
            layout = (n // 16, 8, D) if stripe == 11 else (D, n // 16, 8)
            return torch.stack(
                [lo.view(layout), hi.view(layout)], dim=1 if stripe == 11 else 2
            ).reshape(-1, lo.shape[1])

        params = [original(p) for p in params[:18]] + [None] * 3
        if i in model.banks:
            for bank in model.banks[i]:
                scales = bank.scales.cpu()
                if getattr(bank.scales, "paged_e8m0", False):
                    from decode.exponents import restore

                    scales = restore(
                        scales, (*bank.host.shape[:2], bank.host.shape[2] // 16)
                    )
                params.extend([bank.host, None, scales, None])
        x = block(x, params, {})
    y = rms(model.final.cpu() @ x, model.norm.cpu())
    target = torch.cat(
        [cpu_half(w).float() @ y for head in model.head for w in head.split(8192)]
    )
    delta = (target - actual).abs()
    return {
        "token": token,
        "logits": len(target),
        "cosine": F.cosine_similarity(target.double(), actual.double(), dim=0).item(),
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "top1_torch": target.argmax().item(),
        "top1_turimper": actual.argmax().item(),
    }
