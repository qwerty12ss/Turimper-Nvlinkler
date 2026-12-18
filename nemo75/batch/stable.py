"""Dense FP16 x FP16 projections using the same reduction for each suffix size."""

import torch
from batch.group import call, library


def product(x, w, out_dtype=torch.half):
    assert (
        x.is_contiguous() and w.T.is_contiguous() and x.dtype == w.dtype == torch.half
    )
    assert x.shape[1] == w.shape[0] and out_dtype in (torch.float32, torch.half)
    out = torch.empty((len(x), w.shape[1]), device=x.device, dtype=out_dtype)
    with torch.cuda.device(x.device):
        call(
            library("stable").stable_mm,
            x.shape[1],
            out.shape[1],
            len(x),
            int(out_dtype == torch.half),
            x,
            w,
            out,
        )
    return out
