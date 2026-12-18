"""Mirror an immutable prefix of DSA keys, only while decoding long inputs."""

import ctypes as C

import torch

from engine import SHAPE, pointers, sync


class Mirror:
    def __init__(self, m):
        self.model = m
        self.cut = 0
        self.copies = {}

    @staticmethod
    def partition(n):
        if n >= 491520:
            return 229376
        if n >= 458752:
            return 196608
        if n >= 229376:
            return 98304
        if n >= 163840:
            return 65536
        if n >= 114688:
            return 49152
        return 0

    def bind(self, tables, cut):
        sync()
        entries = [
            tables[i][1] if i in tables else None
            for i, k in enumerate(SHAPE)
            if k != "E"
        ]
        bind = self.model.lib.bind_mirrors
        bind.restype = C.c_char_p
        error = bind(pointers(entries), cut)
        if error:
            raise RuntimeError(error.decode())
        self.copies = tables
        self.cut = cut

    def prepare(self, cut):
        if self.cut and self.cut != cut:
            self.bind({}, 0)

    def allocate(self, cut):
        tables = {}
        for i, k in self.model.indices.items():
            peer = 1 - k.rank
            x = torch.empty((cut, 128), dtype=k.keys.dtype, device=peer)
            table = torch.tensor([0, x.data_ptr()], dtype=torch.int64, device=peer)
            tables[i] = (x, table)
        return tables

    def update(self, cut, cached):
        if not cut:
            return
        if cut != self.cut:
            try:
                tables = self.allocate(cut)
            except torch.cuda.OutOfMemoryError:
                # Splitting is optional. The complete owner-side index is valid.
                return
            self.bind(tables, cut)
            cached = 0
        if cached < cut:
            for i, (x, table) in self.copies.items():
                x[cached:].copy_(
                    self.model.indices[i].keys[cached:cut], non_blocking=True
                )
            sync()
