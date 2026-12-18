"""Reversible storage of E8M0 bytes. The entire page falls back on any outlier."""

import numpy as np
import torch

SPAN = 256


def encode(tensor):
    if tensor.dtype != torch.uint8 or tensor.numel() % SPAN:
        raise ValueError("invalid exponent array")
    data = tensor.contiguous().cpu().numpy().reshape(-1, SPAN)
    keep = (data.min(1) >= 119) & (data.max(1) <= 122)
    raw = data[~keep]
    small = data[keep].reshape(-1, SPAN // 4, 4) - np.uint8(119)
    packed = (
        small[..., 0] | small[..., 1] << 2 | small[..., 2] << 4 | small[..., 3] << 6
    )
    offset = np.empty(len(data), dtype="<u4")
    offset[keep] = 4 * len(data) + np.arange(len(packed), dtype=np.uint32) * (SPAN // 4)
    offset[~keep] = (
        4 * len(data) + packed.size + np.arange(len(raw), dtype=np.uint32) * SPAN + 1
    )
    return torch.from_numpy(
        np.concatenate([offset.view(np.uint8), packed.ravel(), raw.ravel()])
    )


def restore(tensor, shape):
    data = tensor.cpu().numpy()
    count = int(np.prod(shape)) // SPAN
    offsets = data[: count * 4].view("<u4")
    full = np.empty((count, SPAN), dtype=np.uint8)
    raw = offsets & 1 != 0
    raw_bytes = data[(offsets[raw, None] - 1) + np.arange(SPAN, dtype=np.uint32)]
    packed = data[offsets[~raw, None] + np.arange(SPAN // 4, dtype=np.uint32)]
    full[raw] = raw_bytes
    decoded = np.empty((*packed.shape, 4), dtype=np.uint8)
    for k in range(4):
        decoded[:, :, k] = ((packed >> (2 * k)) & 3) + 119
    full[~raw] = decoded.reshape(-1, SPAN)
    return torch.from_numpy(full.reshape(shape))


def to_device(tensor, d):
    encoded = encode(tensor)
    if encoded.numel() >= tensor.numel():
        return tensor.to(d)
    if not torch.equal(tensor, restore(encoded, tensor.shape)):
        raise ValueError("lossless E8M0 storage failed round trip")
    result = encoded.to(d)
    result.paged_e8m0 = True
    return result
