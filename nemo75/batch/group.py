"""Grouped MXFP4 expert dispatch for SM75."""

import ctypes as C
from functools import lru_cache
import torch
from engine import H, L, K, E, STATE, pointers


@lru_cache()
def library(name):
    return C.CDLL(str(STATE / (name + ".so")))


def call(op, *args):
    assert all(
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.device.index == torch.cuda.current_device()
        for t in args
    )
    ptrs = [
        C.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args
    ]
    stream = C.c_void_p(torch.cuda.current_stream().cuda_stream)
    err = op(*ptrs, stream)
    if err:
        raise RuntimeError(f"{op.__name__} returned CUDA {err}")


def organize(ids):
    flat = ids.flatten()
    order = flat.argsort().int()
    inv = torch.empty_like(order)
    inv.scatter_(
        0, order.long(), torch.arange(len(order), device=ids.device, dtype=torch.int32)
    )
    counts = torch.zeros(E + 1, device=ids.device, dtype=torch.int32)
    counts.scatter_add_(0, flat.long() + 1, torch.ones_like(order))
    return counts.cumsum(0, dtype=torch.int32), order, inv


streams = {}


def grouped(
    bank, parts, prob, x, mode=0, debug=False, name="divide", host_offsets=None
):
    rows = x.shape[0]
    nnz = rows * K
    opts = dict(device=x.device)
    h = torch.empty((nnz, H), dtype=torch.half, **opts)
    y = torch.empty((nnz, L), dtype=torch.float32, **opts)
    out = torch.empty((rows, L), dtype=torch.float32, **opts)
    jobs = torch.empty((nnz // 16 + E + 1, 3), dtype=torch.int32, **opts)
    lib = library("group75")
    with torch.cuda.device(x.device):
        cold = getattr(bank, "prefill_scratch", None)
        if cold is None:
            cold = torch.empty(
                (
                    E - getattr(bank, "allocation_min", bank.capacity),
                    2,
                    bank.host.shape[-1],
                ),
                dtype=torch.uint8,
                **opts,
            )
        if name == "tail":
            # A small append can touch at most rows*K cold experts. Reindex
            # just the non-empty cold runs, preserving the live hot map.
            active = (bank.slot < 0) & (parts[0][1:] != parts[0][:-1])
            slot = torch.where(
                active, -active.cumsum(0, dtype=torch.int32), bank.slot
            )
        elif getattr(bank, "fetched", False):
            _, slot, slots, _, _ = bank.ahead_map
        elif not hasattr(bank, "staging") or bank.staging[0] != bank.slot._version:
            mask = bank.slot < 0
            slot = torch.where(mask, -mask.cumsum(0, dtype=torch.int32), bank.slot)
            slot_cpu = slot.cpu()
            if (
                slot_cpu.min().item() < -len(cold)
                or slot_cpu.max().item() >= bank.capacity
            ):
                raise RuntimeError("expert slot out of range")
            bank.staging = (bank.slot._version, slot, slot_cpu)
        if name != "tail" and not getattr(bank, "fetched", False):
            _, slot, slots = bank.staging
        src = pointers([bank.host, bank.payload, bank.scales, slot])
        if name in ("dma", "divide"):
            off = parts[0].cpu() if host_offsets is None else host_offsets
            if name == "divide":
                if bank.rank not in streams:
                    streams[bank.rank] = torch.cuda.Stream(device=bank.rank)
                stream = streams[bank.rank]
                need = off
                if getattr(bank, "fetched", False):
                    if bank.remaining is None:
                        need = None
                    else:
                        need = torch.nn.functional.pad(
                            off.diff() * bank.remaining, (1, 0)
                        ).cumsum(0, dtype=torch.int32)
                if need is not None:
                    stream.wait_stream(torch.cuda.current_stream())
                    cold.record_stream(stream)
                slices, cold_mode = getattr(bank, "pipeline", (0, mode))
                if slices:
                    work = torch.cuda.current_stream()
                    p = pointers([cold, bank.payload, bank.scales, slot])
                    args = (p, rows, *parts, prob, x, h, y, out, jobs)
                    for i in range(slices):
                        lo, hi = i * E // slices, (i + 1) * E // slices
                        if need is not None:
                            with torch.cuda.stream(stream):
                                call(lib.fetch_range, src, need, slots, cold, lo, hi)
                        if i == 0:
                            call(lib.run_group, mode, *args, 1)
                        work.wait_stream(stream)
                        call(lib.run_group, cold_mode, *args, (lo << 2) | (hi << 12))
                    return (out, h, y, jobs) if debug else out
                if need is not None:
                    with torch.cuda.stream(stream):
                        call(lib.fetch_dma, src, need, slots, cold)
            else:
                call(lib.fetch_dma, src, off, slots, cold)
        elif name in ("small", "tail"):
            call(lib.fetch_active, src, parts[0], cold)
        else:
            raise ValueError(f"unknown expert scheduling mode {name}")
        p = pointers([cold, bank.payload, bank.scales, slot])
        args = (mode, p, rows, *parts, prob, x, h, y, out, jobs)
        if name == "divide":
            call(lib.run_group, *args, 1)
            torch.cuda.current_stream().wait_stream(stream)
            call(lib.run_group, *args, 2)
        else:
            call(lib.run_group, *args, 0)
    return (out, h, y, jobs) if debug else out
