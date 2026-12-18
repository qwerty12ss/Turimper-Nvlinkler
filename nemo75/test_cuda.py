"""Small GPU checks independent of the installed checkpoint."""

import torch

from engine import (
    I32,
    PER_MATRIX,
    U8,
    C,
    D,
    E,
    H,
    K,
    L,
    devices,
    native,
    pointers,
    sync,
)
from reference import block, rms, unpack


def test():
    devices()
    lib = native()
    torch.manual_seed(17)

    def rand(*shape, d=0):
        return torch.randn(*shape, device=d)

    def weights(*shape, d=0):
        return torch.empty(*shape, device=d, dtype=torch.half).normal_(std=0.008)

    banks = []
    for d in (0, 1):
        host = torch.randint(256, (K, 2, PER_MATRIX), dtype=U8, pin_memory=True)
        gpu = host[:5].to(d)
        scale = torch.randint(115, 120, (K, 2, PER_MATRIX // 16), device=d, dtype=U8)
        slot = torch.arange(E, device=d, dtype=I32)
        slot[5:] = -1
        banks.append([host, gpu, scale, slot])
    host, gpu, scale, slot = banks[0]
    x = rand(L + 2 * K)
    x[L + K :].view(I32).copy_(torch.arange(K))
    h = rand(K, H)
    y = rand(K, L)
    sync()
    original = x[:L].clone()
    x[:L] = original.view(-1, 32).T.contiguous().flatten()
    lib.test_expert(pointers(banks[0]), x, h, y)
    for i in [0, 5, 9]:
        a = unpack(host[i, 0].cuda(), scale[i, 0], H, L)
        b = unpack(host[i, 1].cuda(), scale[i, 1], L, H)
        hidden = (16 * torch.tanh((a @ original) / 16)).relu().square()
        expect = (b @ hidden) * x[L + i]
        torch.testing.assert_close(
            h[i].view(32, -1).T.flatten(), hidden, rtol=1.0e-4, atol=2.0e-6
        )
        torch.testing.assert_close(y[i], expect, rtol=1.0e-4, atol=2.0e-6)
    print("MXFP4 OK, pinned host and GPU")
    em = weights(4, D).cpu().pin_memory()
    out = weights(262144, D, d=1)
    token = torch.tensor([1], device=0, dtype=I32)
    logits = rand(262144, d=1)
    fr = rand(3, d=1)
    fn = rand(D, d=1)
    head0 = out[:131072].to(0)
    lib.init(em, head0, out[131072:], fr, fn, token, logits)
    keep = []
    state = []
    for d in [0, 1]:

        def t(*shape, d=d):
            return rand(*shape, d=d)

        def w(*shape, d=d):
            return weights(*shape, d=d)

        ar, an, ff, ffn = t(9), t(D), t(9), t(D)
        bias = torch.full((E,), -1e4, device=d)
        bias[:K] = 0
        if d == 0:
            cache, rec = t(16896 * 3), t(24 * 64 * 128)
            att = [w(18528, D), w(D, 1536), t(16896, 4), t(48).abs(), t(1536)]
            state.append(rec)
        else:
            cache, rec = t(2048, 512), None
            att = [w(4608, D), w(D, 4096), None, None, None]
        state.append(cache)
        args = [
            ar,
            an,
            ff,
            ffn,
            t(3),
            t(D),
            *att,
            w(4096, D),
            w(D, 4096),
            w(E, D),
            w(L, D),
            w(D, L),
            bias,
            t(L),
            cache,
            rec,
            torch.zeros(E, device=d, dtype=I32),
            *banks[0],
            *banks[1],
        ]
        keep.extend(args)
        a = pointers(args)
        lib.push(d, a, C.c_size_t(C.sizeof(a)))

    def seq(graph, overlap):
        for buf in state:
            buf.zero_()
        lib.reset()
        for i in [1, 2, 3]:
            token.fill_(i)
            sync()
            lib.step(int(i == 3), graph, overlap)
        return logits.clone().cpu()

    expected = seq(0, 0)
    assert torch.isfinite(expected).all() and expected.std() > 0
    torch.testing.assert_close(seq(0, 1), expected, rtol=0, atol=0)
    lib.capture(1)
    for _ in range(3):
        torch.testing.assert_close(seq(1, 1), expected, rtol=0, atol=0)
    states = [{}, {}]
    for i in [1, 2, 3]:
        x = em[i].float().expand(3, D)
        for d in (0, 1):
            x = block(x.to(d), keep[29 * d : 29 * (d + 1)], states[d])
    ref = rms(fr @ x, fn)
    target = torch.cat([chunk.float() @ ref for chunk in out.split(16384)]).cpu()
    print(
        "Compared to PyTorch",
        (target - expected).abs().max().item(),
        torch.nn.functional.cosine_similarity(target, expected, dim=0).item(),
    )
    torch.testing.assert_close(target, expected, atol=2.0e-4, rtol=3.0e-4)
    print("TP2 graph, overlap, two attention types and reset OK", expected.std().item())


if __name__ == "__main__":
    test()
