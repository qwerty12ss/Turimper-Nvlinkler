"""Check all causal scores, including odd lengths and partial DSA query tiles."""

from pathlib import Path
import ctypes
import torch

from batch.group import call
from engine import STATE


def check():
    op = ctypes.CDLL(str(Path(STATE) / "score.so")).batch_score
    for d in (0, 1):
        with torch.cuda.device(d):
            gen = torch.Generator(device=d).manual_seed(411)
            keys = torch.randn((524288, 128), dtype=torch.half, device=d, generator=gen)
            for total, rows in (
                (24575, 1),
                (24576, 17),
                (24577, 33),
                (65535, 127),
                (131073, 65),
                (262143, 31),
                (262144, 32),
                (262145, 3),
                (524287, 31),
                (524288, 32),
            ):
                first = total - rows
                stride = (total + 7) // 8 * 8
                q = torch.randn(
                    (rows, 4, 128), dtype=torch.half, device=d, generator=gen
                )
                w = torch.randn((rows, 4), device=d, generator=gen)
                ref = torch.full((rows, stride), float("nan"), device=d)
                out = torch.full_like(ref, float("nan"))
                for mode, dest in ((2, ref), (4, out)):
                    call(op, mode, rows, first, stride, q, keys, w, dest)
                for j in range(rows):
                    n = first + j + 1
                    assert torch.equal(
                        ref[j, :n].view(torch.int32), out[j, :n].view(torch.int32)
                    )
                    assert torch.isfinite(out[j, :n]).all()
                del ref, out, dest
            print("DSA score parity", d, flush=True)


if __name__ == "__main__":
    check()
