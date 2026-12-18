"""One fixed allocation shared by the dynamically selected verification widths."""

import ctypes as C

import torch
from engine import D


class Verifier:
    def __init__(self, m, width=6):
        self.m = m
        if getattr(m, "residency", None) and m.residency.width < width:
            raise ValueError("insufficient expert staging for verifier width")
        self.width = width
        self.tokens = torch.empty(width, device=0, dtype=torch.int32)
        self.logits = torch.empty((width, 262144), device=1)
        self.hidden = torch.empty((width, D), device=1)
        self.m.lib.setup_verify(width, self.tokens, self.logits, self.hidden)
        # This buffer must outlive the CUDA graphs, including all replays.
        self.host_ids = None
        if hasattr(m.lib, "bind_picks"):
            self.host_ids = torch.empty(12, pin_memory=True, dtype=torch.int32)
            bind = m.lib.bind_picks
            bind.restype = C.c_char_p
            err = bind(C.c_void_p(self.host_ids.data_ptr()))
            if err:
                raise RuntimeError(err.decode())
        self.pending = 0

    def predict(self, ids):
        n = len(ids)
        if not 2 <= n <= self.width or self.m.pos + n > self.m.indices[5].limit:
            raise ValueError("invalid verification width")
        self.tokens[:n].copy_(torch.as_tensor(ids, dtype=torch.int32))
        torch.cuda.current_stream(0).synchronize()
        self.m.lib.verify_at(n, self.m.pos)
        self.pending = n
        return self.logits[:n].argmax(-1).tolist()

    def commit(self, n):
        if not 0 < n <= self.pending:
            raise ValueError("cannot commit unverified tokens")
        self.m.lib.commit_accepted(n)
        self.m.pos += n
        self.pending = 0
