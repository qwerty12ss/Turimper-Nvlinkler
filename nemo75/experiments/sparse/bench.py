"""Full-precision score tiling and bounded sample selection on Turing."""

import json
from pathlib import Path
import torch
from batch.group import library, call


def microseconds(func):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    func()
    begin.record()
    for _ in range(10):
        func()
    end.record()
    end.synchronize()
    return round(begin.elapsed_time(end) * 100, 2)


def compare():
    torch.cuda.set_device(0)
    torch.manual_seed(7825)
    results = []
    for n in (8192, 32768, 65536, 131072, 196608, 262144):
        batch = min(2**25 // n // 16 * 16, 1024)
        first = n - batch
        keys = torch.randn((n, 128), device=0, dtype=torch.half)
        q = torch.randn((batch, 4, 128), device=0, dtype=torch.half)
        w = torch.randn((batch, 4), device=0)
        ref = torch.zeros((batch, n), device=0)
        out = torch.zeros_like(ref)
        positions = torch.arange(batch, device=0)
        mask = positions[None, :] > positions[:, None]
        expected = torch.empty((batch, 2048), dtype=torch.int32, device=0)
        actual = torch.empty_like(expected)
        counts = torch.empty(batch, dtype=torch.int32, device=0)
        result = dict(n=n, batch=batch, scores={}, selection={}, fallback={})
        for mode in range(-1, 9):

            def score():
                if mode == -1:
                    call(
                        library("score").batch_score,
                        2,
                        batch,
                        first,
                        n,
                        q,
                        keys,
                        w,
                        ref,
                    )
                else:
                    call(
                        library("extra_score").extra_score,
                        mode,
                        batch,
                        first,
                        n,
                        q,
                        keys,
                        w,
                        out,
                    )

            result["scores"][mode] = microseconds(score)
            if mode < 0:
                ref[:, first:].masked_fill_(mask, 0)
            else:
                out[:, first:].masked_fill_(mask, 0)
                assert torch.equal(out, ref), ("score", n, mode)
        del out, q, keys
        for case in range(5):
            if case == 1:
                ref.zero_()
            if case == 2:
                ref.normal_().round_()
            if case == 3:
                ref.uniform_(-1.0, -0.9999999)
            if case == 4:
                ref.normal_()
            for mode in range(-1, 4):

                def select():
                    if mode == -1:
                        call(
                            library("rank").batch_select, batch, first, n, ref, expected
                        )
                    else:
                        call(
                            library("sample").sample_select,
                            mode,
                            batch,
                            first,
                            n,
                            ref,
                            actual,
                            counts,
                        )

                if case == 0:
                    result["selection"][mode] = microseconds(select)
                    if mode >= 0:
                        cap = [4000, 4000, 8128, 6144][mode]
                        result["fallback"][mode] = int(
                            ((counts > cap) | (counts < 2048)).sum().item()
                        )
                else:
                    actual.fill_(-1)
                    select()
                if mode >= 0:
                    assert torch.equal(actual, expected), ("selection", n, case, mode)
        print("sparse", result, flush=True)
        results.append(result)
        Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2))
        del ref, expected, actual
    return results
