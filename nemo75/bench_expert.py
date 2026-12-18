"""Warm per-rank W1+W2 timing with 0, 2 and 10 host misses."""

import ctypes as C
import json
import statistics

import torch

from engine import I32, PER_MATRIX, U8, H, K, L, devices, native, pointers, sync

devices()
torch.manual_seed(7)
lib = native()
host = torch.randint(256, (K, 2, PER_MATRIX), dtype=U8, pin_memory=True)
gpu = host.cuda()
scales = torch.randint(115, 120, (K, 2, PER_MATRIX // 16), device=0, dtype=U8)
route = torch.randn(L + 2 * K, device=0)
route[L + K :].view(I32).copy_(torch.arange(K))
plain = route.clone()
route[:L] = route[:L].view(-1, 32).T.contiguous().flatten()
h = torch.empty(K, H, device=0)
y = torch.empty(K, L, device=0)
for misses in [0, 2, 10]:
    slots = torch.arange(K, device=0, dtype=I32)
    slots[:misses] = -1
    a = pointers([host, gpu, scales, slots])
    sync()
    times = [[], []]
    check = None
    for i in range(10):
        for packed in [0, 1] if i % 2 == 0 else [1, 0]:
            ms = C.c_float()
            lib.time_expert(
                a, route if packed else plain, h, y, 80, C.byref(ms), packed
            )
            if check is None:
                check = y.clone()
            torch.testing.assert_close(y, check, rtol=0, atol=0)
            if i >= 2:
                times[packed].append(ms.value * 1000 / 80)
    print(
        json.dumps(
            {
                "misses": misses,
                "plain_us": statistics.median(times[0]),
                "packed_us": statistics.median(times[1]),
                "check": y.sum().item(),
            }
        )
    )
w = torch.empty(262144, 3072, dtype=torch.half, device=0).normal_(std=0.01)
x = torch.randn(3072, device=0)
y = torch.empty(len(w), device=0)
for rows in [18528, 4096, 262144]:
    times = []
    n = 64 if rows < 20000 else 6
    for i in range(6):
        ms = C.c_float()
        lib.time_dense(w, x, y, rows, n, C.byref(ms))
        if i:
            times.append(ms.value * 1000 / n)
    print(
        rows,
        round(statistics.median(times), 2),
        "us",
        round(rows * 6144 / (statistics.median(times) * 1000), 2),
        "GB/s",
        float(y[:rows].sum()),
    )
