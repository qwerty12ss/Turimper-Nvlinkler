"""Compare complete position lists on boundary tiles, dense ties and long DSA rows."""

import json
from pathlib import Path
import torch
from batch.group import library, call


def check(bench=False):
    torch.manual_seed(392)
    results = []
    rank = library("rank")
    modes = range(4) if bench else [0]
    for n in (
        2049,
        2079,
        4093,
        4096,
        8191,
        16384,
        32768,
        33792,
        65536,
        114687,
        115017,
        131072,
        196613,
        262143,
        262144,
        327679,
        327808,
        520193,
        524288,
    ):
        rows = min(1024, 2**25 // n // 16 * 16, n - 2048)
        stride = (n + 7) // 8 * 8
        scores = torch.empty((rows, stride), device=0)
        ref = torch.empty((rows, 2048), dtype=torch.int32, device=0)
        out = torch.empty_like(ref)

        def run(mode):
            if mode < 0:
                call(
                    rank.original_select
                    if hasattr(rank, "original_select")
                    else rank.batch_select,
                    rows,
                    n - rows,
                    stride,
                    scores,
                    ref,
                )
            elif bench:
                call(
                    library("radix").new_select,
                    mode,
                    rows,
                    n - rows,
                    stride,
                    scores,
                    out,
                )
            else:
                call(rank.batch_select, rows, n - rows, stride, scores, out)

        for case in range(6):
            if case == 0:
                scores.zero_()
            if case == 1:
                scores.normal_().round_()
            if case == 2:
                scores.uniform_(-0.001, 0.001)
            if case == 3:
                scores.uniform_(-2.0, -1.9999998)
            if case == 4:
                scores.zero_()
                scores[:, ::7].fill_(-0.0)
                scores[:, 2::149].fill_(3.0)
            if case == 5:
                scores.normal_()
            run(-1)
            for mode in modes:
                out.fill_(-1)
                run(mode)
                assert torch.equal(out, ref), (n, case, mode, (out != ref).sum().item())
            # Stable reference for first, last and middle causal row.
            for j in sorted({0, rows // 2, rows - 1}):
                ids = (
                    scores[j, : n - rows + j + 1]
                    .argsort(descending=True, stable=True)[:2048]
                    .sort()
                    .values
                )
                assert torch.equal(ref[j], ids), (n, case, j)
        report = dict(n=n, rows=rows, cases=6)
        if bench:
            times = {}
            for mode in [-1, *modes]:
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                run(mode)
                start.record()
                for _ in range(10):
                    run(mode)
                stop.record()
                stop.synchronize()
                times[mode] = round(start.elapsed_time(stop) * 100, 2)
            report["us"] = times
        results.append(report)
        print("radix", report, flush=True)
        if bench:
            path = Path(__file__).resolve().parent / "experiments/long/radix.json"
            path.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    check()
