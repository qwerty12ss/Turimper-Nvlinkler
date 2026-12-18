"""One exact-size, NUMA-local, pinned host bank for both halves of all experts."""

import atexit
import ctypes as C
import mmap
import os
from pathlib import Path
import torch


def locality(node):
    file = Path(f"/sys/devices/system/node/node{node}/meminfo")
    data = {s[2]: int(s[3]) for s in map(str.split, file.read_text().splitlines())}
    return 1024 * (
        data["MemFree:"]
        + data["Active(file):"]
        + data["Inactive(file):"]
        - data["Dirty:"]
        - data["Writeback:"]
    )


def pin_bank(layers, experts, per_matrix, node):
    size = layers * 2 * experts * 2 * per_matrix
    # Only bind this mapping. Leave file cache, CPU weights and the rest of
    # the process on their normal policies. Skip if local capacity is tight.
    if not 0 <= node < 64 or locality(node) < size + 5 * 2**30:
        print(
            "local memory insufficient, using standard pinned allocations", flush=True
        )
        return None
    numa = C.CDLL("libnuma.so.1", use_errno=True)
    mask = C.c_ulong(1 << node)
    backing = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    address = C.addressof(C.c_char.from_buffer(backing))
    rc = numa.mbind(C.c_void_p(address), C.c_size_t(size), 2, C.byref(mask), 64, 0)
    if rc != 0:
        print("NUMA bind failed:", os.strerror(C.get_errno()), flush=True)
        backing.close()
        return None
    backing.madvise(mmap.MADV_HUGEPAGE)
    blocks = torch.frombuffer(backing, dtype=torch.uint8).view(
        layers, 2, experts, 2, per_matrix
    )
    blocks.zero_()
    runtime = torch.cuda.cudart()
    pinned = []

    def release():
        while pinned:
            p = pinned.pop()
            code = int(runtime.cudaHostUnregister(p.data_ptr()))
            if code:
                print("cudaHostUnregister", code, flush=True)

    try:
        for part in blocks:
            code = int(runtime.cudaHostRegister(part.data_ptr(), part.numel(), 1))
            if code:
                raise RuntimeError(f"cudaHostRegister code {code}")
            pinned.append(part)
        assert blocks.is_pinned() and blocks[-1, -1].is_pinned()
    except Exception:
        release()
        raise
    atexit.register(release)
    line = next(
        (
            x
            for x in Path("/proc/self/numa_maps").read_text().splitlines()
            if x.startswith(f"{address:x} ")
        ),
        "",
    )
    print(
        "expert host MiB", size // 2**20, "mapping", line.partition(" ")[2], flush=True
    )
    return blocks
