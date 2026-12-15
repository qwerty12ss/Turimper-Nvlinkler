"""Fixed H10 P7 path for H9 (TP2, SM75, one request). No online tuning."""
import ctypes as C
import os
from pathlib import Path

S_FROM = 262144
MIN_WIDTH = 16384
EXTRA_ROWS = 64
_link = None
_announced = False


def graph(prompt_tokens):
    # The full input includes the already computed part of the APC prefix.
    return "S" if prompt_tokens >= S_FROM else "B"


def cut(rows, width, world, requests, k, ratio):
    # This decision must depend only on metadata shared by both ranks.
    if (world == 2 and requests == 1 and rows == 4608 and width >= MIN_WIDTH
            and k == 2048 and ratio == 4):
        return rows // 2 + EXTRA_ROWS
    return 0


def gather_rows(group, block_indices, split):
    # Pad the shorter (second) rank on the left. The two NCCL messages
    # are equally sized, but only real rows enter the attention consumer.
    rows = len(block_indices)
    if group.rank_in_group == 0:
        local = block_indices[:split]
    else:
        block_indices[rows-split:split].fill_(-1)
        local = block_indices[-split:]
    gathered = group.all_gather(local, dim=0)
    block_indices[:split].copy_(gathered[:split])
    block_indices[split:].copy_(gathered[-(rows-split):])


def _binding():
    lib = C.CDLL(str(Path(__file__).with_name("libp7.so")))
    lib.merge_p7.argtypes = [C.c_void_p] * 4
    lib.merge_p7.restype = C.c_int
    return lib


class _Link:
    def __init__(self, tp, sym, buf, lib):
        self.buf = buf
        self.lib = lib
        self.rank = tp.rank_in_group
        self.handle = sym.rendezvous(buf, tp.device_group)
        self.peer = self.handle.get_buffer(self.rank ^ 1, (8, 512), buf.dtype)

    def merge(self, out):
        import torch
        if (out.shape != (8, 512) or out.dtype != torch.int32
                or out.device != self.buf.device or not out.is_contiguous()):
            raise RuntimeError("P7: invalid graph output")
        stream = torch.cuda.current_stream().cuda_stream
        self.handle.barrier(channel=0)
        code = self.lib.merge_p7(self.buf.data_ptr(), self.peer.data_ptr(),
                                 out.data_ptr(), stream)
        if code:
            raise RuntimeError(f"P7: merge launch failed ({code})")
        self.handle.barrier(channel=1)


def setup():
    """Initialize outside capture. Both ranks agree before opening handles."""
    global _link
    if _link is not None:
        return
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    if tp.world_size != 2:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("P7: must initialize before CUDA graph capture")
    # Don't allow a rank-local fallback after P2P communication has started.
    # An unavailable library or unsupported API is checked by both ranks.
    ready = False
    reason = "peer disabled or unavailable"
    if (os.getenv("H10_P7_PEER", "1") != "0"
            and torch.cuda.get_device_capability() == (7, 5)):
        try:
            import torch.distributed._symmetric_memory as sym
            if callable(getattr(sym, "rendezvous", None)) and callable(getattr(sym, "empty", None)):
                lib = _binding()
                buf = sym.empty((8, 512), dtype=torch.int64,
                                device=torch.device("cuda", torch.cuda.current_device()))
                ready = True
        except (ImportError, OSError, AttributeError, RuntimeError, TypeError) as err:
            reason = type(err).__name__
    ok = torch.tensor([int(ready)], dtype=torch.int32, device="cpu")
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=tp.cpu_group)
    if not ok.item():
        print("P7 S fallback to H9 AllGather", tp.rank_in_group,
              "other rank" if ready else reason, flush=True)
        return
    _link = _Link(tp, sym, buf, lib)
    print("P7 symmetric TP2 ready", _link.rank, "S from", S_FROM,
          "prefill cut", 2304 + EXTRA_ROWS, "min width", MIN_WIDTH, flush=True)


def part(q):
    import torch
    if _link is None:
        return q.new_empty((8, 512), dtype=torch.int64)
    if _link.buf.device != q.device:
        raise RuntimeError("P7: link on wrong device")
    return _link.buf


def merge(tp, packed, out):
    global _announced
    if _link is None:
        import shard75
        shard75.merge(tp.all_gather(packed, dim=0), out)
        return
    if packed is not _link.buf or tp.rank_in_group != _link.rank:
        raise RuntimeError("P7: graph buffer/rank mismatch")
    _link.merge(out)
    if not _announced:
        print("P7 S peerhist active", _link.rank, flush=True)
        _announced = True
