"""K7 Marlin routing, only for the explicit SM86 experiment."""
import ctypes
from functools import lru_cache
import os

import torch

enabled = os.getenv("Q4_SM86_ROUTES") == "1"


@lru_cache(maxsize=1)
def library():
    handle = ctypes.CDLL(os.environ["Q4_SM86_LIBRARY"])
    ptr = ctypes.c_void_p
    handle.align_routes.argtypes = [ptr, ctypes.c_int, ptr, ptr, ptr, ptr]
    print("SM86: using K7 Marlin route alignment", flush=True)
    return handle


def align(ids):
    if (ids.shape != (8, 8) or ids.dtype not in (torch.int32, torch.int64)
            or not ids.is_contiguous() or not ids.is_cuda):
        raise ValueError("Expected 8 x 8 contiguous CUDA expert IDs")
    rows = torch.empty(512, dtype=torch.int32, device=ids.device)
    experts = rows.new_empty(64)
    padded = rows.new_empty(1)
    with torch.cuda.device(ids.device):
        rc = library().align_routes(ids.data_ptr(), ids.element_size(), rows.data_ptr(),
                                    experts.data_ptr(), padded.data_ptr(),
                                    torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"CUDA expert alignment failed: {rc}")
    return rows, experts, padded
