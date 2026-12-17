"""Hot, single-chunk H14. All changes to the pool execute on the owning stream."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
import resident13 as rs
from cache_pool import stream,check
lib=C.CDLL(str(Path(__file__).with_name('route14.so')))
P=C.c_void_p
lib.plan14.argtypes=[P]*7
lib.remap14.argtypes=[P,C.c_int,P,P]

class Single:
    def __init__(self,p,b,s):
        self.p=p;self.b=b
        self.s=s
        self.caps=np.array(s.caps,'i4')
        self.pren=np.array(p.hot.cap,'i4')
        self.order=p.hot.order.cpu().numpy().copy()
        self.seed0=np.concatenate(p.layout['seed']).astype('i4')
        assert len(self.seed0)==6912 and self.order.shape==(40,256) and self.order.dtype==np.int32
        assert p.slots==6912 and b.begin==384*2**20 and b.head.nbytes==485*2**20
        assert all(p.offset[l]==(28 if l==39 else 0) for l in range(40))
        assert all(tuple(w.stride(0)*w.element_size() for w in p.gemm[l])==(2**20,2**19) for l in range(40))
        self.info=np.zeros((40,4),'i4')
        self.hot=p.hot
        self.audit=C.CDLL(str(Path(__file__).with_name('libresident13.so'))).audit13
        self.audit.argtypes=[P,P,C.c_int,P,C.c_int,P,P]
    def plan(self):
        p=self.p
        meta=p.meta.view(torch.int32)[:,:512].cpu().contiguous().numpy()
        host=torch.empty((40,1792),dtype=torch.int32,pin_memory=True)
        a=lib.plan14(*(t.ctypes.data for t in (meta,self.caps,self.order,self.pren,self.seed0,host.numpy(),self.info)))
        if not a:return False
        if a!=1:raise RuntimeError(('invalid H14 plan',a))
        self.plan_gpu=host.to(device=p.meta.device,non_blocking=True)
        self.info_list=self.info.tolist()
        return True
    def start(self,verify,mark):
        p,b,s=self.p,self.b,self.s
        s.valid=False
        s.mode=2
        self.verify=verify
        if verify:rs._verify_lru(p,'single-previous')
        mark('r13_snapshot')
        import scale15
        plan = scale15.bind(self)
        if plan is None:
            p.restore(weights=False)
        else:
            scale15.repair(plan,self.plan_gpu,stream())
            check(p.lib.reset_tables(stream()))
            print("H15 repair",p.rank,3328,flush=True)
        mark('r13_restore')
        raw=b.head.view(-1).view(torch.uint8)
        b.slice=raw[b.begin:]
        b.back=b.pin.view(-1).view(torch.uint8)[b.begin:]
        b.active=True
        b.stream=stream()
        b.extra=dict(index=0,gate=0)
        self.backup=(b.slice[:28<<20],b.slice[28<<20:42<<20])
        p.prefill[b.index]=p.gemm[b.index]
        self.done=0
        self.busy=None
        h=p.hot
        self.old=(h.before,h.align,h.after)
        h.before=self.before
        h.align=self.align
        h.after=self.after
        h.live=True;h.split=False
        p._quick14=True
        self.errors=torch.zeros((40,4),dtype=torch.int32,device=p.meta.device)
        if plan is None:
            for l in range(40):
                rs._gather(p,l,self.plan_gpu[l,:256])
        mark('r13_enter')
        print('H14 quick',p.rank,int(self.info[:,3].sum()),int(self.info[:,2].sum()),flush=True)
    def before(self,l,ids):
        p=self.p
        if self.busy is not None or self.done!=l or stream()!=self.b.stream:
            raise RuntimeError(('H14 unexpected layer order',self.done,l,self.busy))
        self.busy=l
        start,n,_,_=self.info_list[l]
        tmp=self.plan_gpu[l]
        for j,w in enumerate(p.gemm[l]):
            self.backup[j][:n*(1048576>>j)].copy_(w[start:start+n].view(-1).view(torch.uint8),non_blocking=True)
        rs._transfer(p,p.gemm[l],(p.banks[l][k] for k in rs._WEIGHTS),tmp.data_ptr()+768*4,n,stream())
        if self.verify:
            for j,key in enumerate(rs._WEIGHTS+rs._SCALES):
                if j<2:
                    src,dst=p.banks[l][key],p.gemm[l][j]
                    count=self.hot.cap[l]
                else:
                    src,dst=p.scales[l,key],p.banks[l][key]
                    count=256
                check(self.audit(src.data_ptr(),dst.data_ptr(),rs._bytes(dst),tmp.data_ptr(),count,self.errors.data_ptr()+(l*4+j)*4,stream()))
        self.hot.calls[l]+=1
        return (40+l,*p.gemm[l])
    def align(self,l,first,second):
        assert self.busy==l
        ptr=self.plan_gpu[l].data_ptr()+256*4
        used=set()
        for kw in (first,second):
            a=kw['expert_ids']
            if a.data_ptr() in used:continue
            assert a.dtype==torch.int32 and a.is_contiguous()
            check(lib.remap14(a.data_ptr(),a.numel(),ptr,stream()))
            used.add(a.data_ptr())
    def after(self,l):
        assert self.busy==l and self.b.stream==stream()
        start,n,paths,_=self.info_list[l]
        ptr=self.plan_gpu[l].data_ptr()+832*4
        for j,w in enumerate(self.p.gemm[l]):
            if paths:check(self.p.lib.compact(w.data_ptr(),ptr,paths,1048576>>j,stream()))
            w[start:start+n].view(-1).view(torch.uint8).copy_(self.backup[j][:n*(1048576>>j)],non_blocking=True)
        self.done+=1
        self.busy=None
    def release(self):
        h=self.hot
        h.before,h.align,h.after=self.old
        self.p._quick14=False
        h.live=False
    def finish(self,mark,rec):
        import hcfast
        p,b,s=self.p,self.b,self.s
        assert self.done==40 and self.busy is None and b.calls==1 and p.hot.chunks==1
        assert all(n==1 for n in self.hot.calls)
        if self.verify:
            assert not self.errors.any().item(),self.errors.cpu().tolist()
            print('H13 bitwise audit',p.rank,'prefill single',flush=True)
        self.release()
        check(p.lib.reset_tables(stream()))
        mark('hot_end')
        hcfast.layout(True);mark('pack')
        p.stamp[0].record()
        for l,seed in p.order.items():
            rs._gather(p,l,self.plan_gpu[l,512:768])
            check(p.lib.set_seed(l,seed.data_ptr(),stream()))
        p.stamp[1].record()
        p.ready=True
        mark('seed')
        b.blocks=b.calls
        b.calls-=1
        b.end_chunk()
        mark('head')
        if self.verify:
            rs._verify(p,s,True)
            rs._verify_lru(p,'single-after')
            assert torch.equal(b.head.view(torch.int16).cpu(),b.pin.view(torch.int16))
            print('H14 lm_head OK',p.rank,b.head.nbytes,flush=True)
        s.valid=True
        rec.update(quick14=True,moves14=self.info[:,3].tolist(),paths14=self.info[:,2].tolist())
