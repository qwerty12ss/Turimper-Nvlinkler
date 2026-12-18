"""MXFP4 grouped GEMM tiles, identical inputs and sampled intermediates checked."""

import json
from pathlib import Path
import torch
from engine import pointers, E, PER_MATRIX, sync
from batch.group import library, call, grouped, organize


def measure(m):
    m.residency.before_prefill()
    torch.cuda.set_device(0)
    torch.manual_seed(522)
    sync()
    torch.cuda.empty_cache()
    result = []
    for layer in (5, 34):
        b = m.banks[layer][0]
        b.prefill_scratch = torch.empty(
            (E - b.capacity, 2, PER_MATRIX), device=0, dtype=torch.uint8
        )
        try:
            for n in (256, 1024, 4096, 6144):
                x = torch.randn((n, 768), device=0, dtype=torch.float16)
                prob = torch.softmax(torch.randn(n, 10, device=0), dim=-1)
                freq = torch.tensor(m.prior[str(layer)], device=0, dtype=torch.float32)
                ids = torch.multinomial(freq, n * 10, replacement=True).view(n, 10)
                parts = organize(ids)
                out, h, y, jobs = grouped(b, parts, prob, x, debug=True, name="dma")
                ref = out.clone()
                indices = torch.arange(0, n * 10, max(1, n // 40), device=0)
                ref_h = h[indices]
                ref_y = y[indices]
                p = pointers([b.prefill_scratch, b.payload, b.scales, b.staging[1]])
                args = (p, n, *parts, prob, x, h, y, out, jobs, 0)
                times = {}
                for mode in range(9):

                    def run():
                        call(library("warp").warp_group, mode, *args)

                    h.fill_(float("nan"))
                    y.fill_(float("nan"))
                    out.fill_(float("nan"))
                    run()
                    assert (
                        torch.equal(out, ref)
                        and torch.equal(h[indices], ref_h)
                        and torch.equal(y[indices], ref_y)
                    ), (layer, n, mode)
                    start = torch.cuda.Event(enable_timing=True)
                    stop = torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(4):
                        run()
                    stop.record()
                    stop.synchronize()
                    times[mode] = round(start.elapsed_time(stop) / 4, 4)
                row = dict(layer=layer, n=n, ms=times)
                print("warp tiles", layer, n, times, flush=True)
                result.append(row)
                Path(__file__).with_suffix(".json").write_text(
                    json.dumps(result, indent=2)
                )
                del out, h, y, jobs, ref, args
        finally:
            b.prefill_scratch = None
        sync()
        torch.cuda.empty_cache()
    return result
