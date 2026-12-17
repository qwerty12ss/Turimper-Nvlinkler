"""One logical TP rank, no per-token log. Histogram order is [phase, layer, expert]."""
from contextlib import closing
import os
import re
import sqlite3
import zlib
import numpy as np
import torch

class Collector:
    def __init__(self, path, batch=4096, device='cuda'):
        self.path = path
        self.key = None
        # The last column traps invalid IDs without indexing past the buffer.
        self.data = torch.zeros((3,40,257), dtype=torch.int32, device=device)
        self.seen = torch.empty_like(self.data[0])
        self.ones = torch.ones((1,batch*8),dtype=torch.int32, device=device).expand(40,-1)

    def start(self, req):
        extra = getattr(req.sampling_params,'extra_args',None) or {}
        key = extra.get('expert_trace_id')
        self.key = key if isinstance(key,str) and re.fullmatch('[a-f0-9]{32}',key) else None
        if self.key:
            self.data.zero_()
            self.p = [0]*40
            self.positions = self.windows = 0

    def before(self, layer, ids):
        if not self.key:
            return
        n = ids.numel()
        if ids.ndim != 2 or ids.shape[1] != 8 or n > self.ones.size(1):
            self.key = None
            return
        idx = ids.reshape(-1).long().clamp_max_(256)
        idx.masked_fill_(idx<0,256)
        self.data[0,layer].scatter_add_(0,idx,self.ones[0,:n])
        self.p[layer] += n//8

    def decode(self, current, real):
        if not self.key:
            return
        if not 1 <= real <= 8:
            self.key = None
            return
        idx = current[:,:real].reshape(40,-1).long().clamp_max_(256)
        idx.masked_fill_(idx<0,256)
        self.data[1].scatter_add_(1,idx,self.ones[:,:real*8])
        self.seen.zero_().scatter_(1,idx,1)
        self.data[2].add_(self.seen)
        self.positions += real
        self.windows += 1

    def finish(self, graphs, expected):
        key, self.key = self.key, None
        if not key:
            return
        try:
            a = self.data.cpu().numpy()
            if (self.p != [expected]*40 or a[:,:,256].any()
                or not (a[0].sum(1)==expected*8).all()
                or not (a[1].sum(1)==self.positions*8).all()
                or (a[2]>self.windows).any() or (a[2]>a[1]).any()):
                print('Expert histogram validation failed',min(self.p),max(self.p),expected,flush=True)
                return
            blob = zlib.compress(a[:,:,:256].astype('<i4',copy=False).tobytes(),1)
            with closing(sqlite3.connect(self.path,timeout=.5)) as db, db:
                row = db.execute('UPDATE calls SET prefill=?,positions=?,windows=?,graphs=?,histogram=? WHERE id=? AND histogram IS NULL',
                                 (expected,self.positions,self.windows,graphs,blob,key))
                if row.rowcount != 1:
                    print('Expert histogram unmatched',flush=True)
        except Exception as exc:
            print('Expert histogram storage failed',type(exc).__name__,flush=True)
