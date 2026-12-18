"""Exact storage for dense matrices in the SM75 computation format."""

import ctypes as C
import torch
from batch.group import library, call


def pack(x):
    """Check all values as they are written. No approximation fallback."""
    if (
        x.dtype != torch.half
        or not x.is_contiguous()
        or x.numel() % 1024
        or x.shape[-1] % 16
    ):
        raise ValueError("invalid input to lossless dense storage")
    with torch.cuda.device(x.device):
        v = torch.empty(
            (len(x), x.shape[1] // 16 * 13), dtype=torch.int16, device=x.device
        )
        v.original_shape = tuple(x.shape)
        errors = torch.zeros(1, device=x.device, dtype=torch.int32)
        call(library("storage").store_dense, x.numel() // 8, x, v, errors)
        if errors.item():
            raise ValueError("dense weights are not representable without loss")
    return v


def expand(x):
    with torch.cuda.device(x.device):
        v = torch.empty(x.original_shape, dtype=torch.half, device=x.device)
        call(library("storage").restore_dense, -1, v.numel() // 8, x, None, v)
        return v


def join(w):
    rows, k = w.original_shape
    dst = w.workspace[: 2 * rows * k].view(-1, k)
    call(
        library("storage").restore_dense,
        getattr(w, "stripe", 0),
        rows * k // 8,
        w,
        C.c_void_p(w.upper.data_ptr()),
        dst,
    )
    return dst


def cpu_half(w):
    """Independent host reader for the CPU logit check, including slices."""
    if w.dtype == torch.half:
        return w.cpu()
    import numpy as np

    if w.dtype != torch.int16 or not w.is_contiguous() or w.shape[1] % 13:
        raise ValueError("invalid dense block")
    src = w.cpu().numpy().view(np.uint32).reshape(-1, 104)
    sign = src[:, 96:].copy().view(np.uint8)
    dst = np.empty((len(src), 32, 8), dtype=np.uint16)
    for k in range(8):
        offset = 32 * (k // 4)
        low = (src[:, offset : offset + 32] >> (k % 4 * 8)) & 255
        high = (src[:, 64:96] >> (4 * k)) & 15
        value = (low | (high << 8)).astype(np.int32)
        half = np.maximum(value, 8 * value - 7168)
        dst[:, :, k] = half | (((sign >> k) & 1).astype(np.int32) << 15)
    return torch.from_numpy(dst.view(np.float16).reshape(len(w), -1))
