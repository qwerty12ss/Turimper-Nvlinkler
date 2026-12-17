"""One-host, single-flight prototype. Reuses the exact install path and P13 packing."""
from pathlib import Path
import os,stat
import torch as t
import torch.distributed as dist
from h22_ops import msize

class LocalWire:
    def __init__(self,eng,root,bits):
        self.eng=eng;self.bits=bits
        self.n=n=msize(bits)
        assert eng.rank in (0,1) and dist.get_world_size(eng.tp)==2
        path=Path(root)/f'w-{bits}'
        assert path.parent.resolve()==path.parent and path.parent.stat().st_mode&0o077==0
        if not eng.rank:
            with path.open('xb') as f:f.truncate(2*n)
        dist.barrier(group=eng.tp)
        mode=path.lstat()
        assert mode.st_uid==os.getuid() and stat.S_ISREG(mode.st_mode) and mode.st_size==2*n and not mode.st_mode&0o077
        self.map=t.from_file(str(path),shared=True,size=n,dtype=t.half,device='cpu')
        self.pinned=t.empty(n,device='cpu',pin_memory=True,dtype=t.half)
        self.image=t.empty(n,device='cuda',dtype=t.half)
        self.ready=t.cuda.Event();self.started=False
        dist.barrier(group=eng.tp)
        if not eng.rank:path.unlink()
    def update(self,payload):
        # The producer cannot start another write until both ranks return from barrier.
        if not self.eng.rank:
            assert payload.dtype==t.half and payload.shape==(self.n,) and payload.device.type=='cpu'
            self.map.copy_(payload)
        if not self.eng.handshake(1):raise RuntimeError('missing profile')
        if self.started:self.ready.synchronize()
        self.pinned.copy_(self.map)
        dist.barrier(group=self.eng.tp)
        self.image.copy_(self.pinned,non_blocking=True)
        self.eng.op.install(self.bits,self.image)
        self.ready.record()
        self.started=True
