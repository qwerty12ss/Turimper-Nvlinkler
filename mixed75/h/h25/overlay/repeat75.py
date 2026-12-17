"""SM75, TP2, one prompt at a time. Called only during H prefill."""
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import torch

@lru_cache(maxsize=32)
def no_stream_k(tuning):
    profiles = json.loads(tuning)
    for lower, upper, cfg in profiles:
        cfg["use_stream_k"] = False
    return json.dumps(profiles)

def sort_routes(rows, experts, padded_count, tile, count):
    import pp20
    return pp20.sort(rows,experts,padded_count,tile,count,_old)
def _old(rows, experts, padded_count, tile, count):
    if count < 256:
        return
    if count >= 65535 or rows.dtype != torch.int32 or experts.dtype != torch.int32:
        raise ValueError("Requires int32 routes and <65535 expanded rows per chunk")
    # Keep Marlin's actual contiguous expert segments, even when the map to
    # local NVFP4 weights permutes the numeric order of their expert IDs.
    seg = torch.cat((experts.new_zeros(1),
                     torch.cumsum(experts[1:] != experts[:-1], 0, dtype=torch.int32)))
    pos = torch.arange(rows.numel(), device=rows.device, dtype=torch.int32)
    key = (seg.repeat_interleave(tile)[:rows.numel()] << 16) | (rows & 65535)
    key.masked_fill_(pos >= padded_count, 0x7fffffff)
    ordered = torch.sort(key).values
    rows.copy_(torch.where(pos < padded_count, ordered & 65535, rows))

@lru_cache(maxsize=1)
def _load():
    lib = ct.CDLL(str(Path(__file__).with_name("stable.so")))
    p, i = ct.c_void_p, ct.c_int
    lib.stable.argtypes = [p, p, p, i, i, i, p, p]
    lib.stable.restype = i
    return lib

def stable_qsa(scores, visible, blocks):
    if (scores.ndim != 2 or scores.dtype != torch.float32 or
        scores.shape[0] != visible.numel() or blocks.shape != (visible.numel(), 512)
        or blocks.dtype != torch.int32 or visible.dtype != torch.int32
        or not scores.is_contiguous() or not blocks.is_contiguous()):
        raise ValueError("Requires contiguous float32 rows and 512 int32 block IDs")
    rc = _load().stable(scores.data_ptr(), visible.data_ptr(), blocks.data_ptr(),
                       len(scores), scores.stride(0), max(1, visible.stride(0)), None,
                       torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"QSA correction failed, CUDA error {rc}")
