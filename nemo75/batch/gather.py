"""One-layer lookahead across NVLink with the original GEMM sizes and order."""

import ctypes as C
import torch
from batch.stable import product
from batch.group import library, call


class Gather:
    def __init__(self, m, blocks, rows=0):
        self.split = getattr(m, "share_min", 1) <= rows <= getattr(m, "share_limit", 0)
        self.split_w1 = rows > 16
        if not hasattr(m, "transfer_streams"):
            m.transfer_streams = [torch.cuda.Stream(device=d) for d in (0, 1)]
        self.streams = m.transfer_streams
        self.queue = [[], []]
        self.head = [0, 0]
        self.blocks = blocks
        for w in m.refs:
            if hasattr(w, "upper") and not self.sharded(w):
                self.queue[w.device.index].append(w)
        for d in (0, 1):
            self.start(d)

    def start(self, d):
        s = self.streams[d]
        if self.head[d] == len(self.queue[d]):
            return
        w = self.queue[d][self.head[d]]
        assert w.is_contiguous() and w.upper.is_contiguous() and w.numel() % 8 == 0
        assert w.workspace.numel() >= 2 * w.numel()
        s.wait_stream(torch.cuda.current_stream(d))
        with torch.cuda.stream(s):
            if hasattr(w, "original_shape"):
                from decode.compact import join

                join(w)
                return
            call(
                library("gather").reassemble,
                self.blocks,
                getattr(w, "stripe", 0),
                w.numel() // 8,
                w,
                C.c_void_p(w.upper.data_ptr()),
                w.workspace,
            )

    def sharded(self, w):
        stripe = getattr(w, "stripe", 0)
        return self.split and (stripe == 0 or (stripe == 11 and self.split_w1))

    def mm(self, x, w):
        if self.sharded(w):
            # For short suffixes, transferring activations costs less than
            # reconstructing entire matrices. Each GPU owns whole output rows.
            remote = x.to(w.upper.device, non_blocking=True)
            lo, hi = w, w.upper
            if hasattr(w, "original_shape"):
                from decode.compact import expand

                lo, hi = expand(lo), expand(hi)
            a = product(x, lo.T, torch.float32)
            b = product(remote, hi.T, torch.float32).to(w.device, non_blocking=True)
            if getattr(w, "stripe", 0) == 11:
                return torch.stack([t.view(len(x), -1, 8) for t in (a, b)], 2).reshape(
                    len(x), -1
                )
            return torch.cat((a, b), 1)
        d = w.device.index
        assert w is self.queue[d][self.head[d]]
        torch.cuda.current_stream(d).wait_stream(self.streams[d])
        rows, k = getattr(w, "original_shape", w.shape)
        full = w.workspace[: 2 * rows * k].view(-1, k)
        result = product(x, full.T, out_dtype=torch.float32)
        self.head[d] += 1
        self.start(d)
        return result

    def close(self):
        for d in (0, 1):
            torch.cuda.current_stream(d).wait_stream(self.streams[d])
