"""Swap exact storage formats within a single experimental worker."""
import batch.gather as bg
import batch.waves as wg
from batch.group import library,call
from batch.stable import product
from engine import pointers
import ctypes as C

def compact_tensor(x):
    assert x.dtype==torch.half and x.is_contiguous() and x.numel()%1024==0
    with torch.cuda.device(x.device):
        v=torch.empty(x.numel()//16*13,dtype=torch.int16,device=x.device)
        v.original_shape=tuple(x.shape)
        errors=torch.zeros(1,device=x.device,dtype=torch.int32)
        call(library('prof/storage').store_dense,x.numel()//8,x,v,errors)
        assert not errors.item(),(x.shape,errors.item())
        check=expand_tensor(v)
        assert torch.equal(check.view(torch.int16),x.view(torch.int16))
    return v

def expand_tensor(x):
    with torch.cuda.device(x.device):
        v=torch.empty(x.original_shape,dtype=torch.half,device=x.device)
        call(library('prof/storage').restore_dense,-1,v.numel()//8,x,None,v)
        return v

def rewrite(m,flags):
    sync()
    # No graph runs between releasing old storage and capturing updated addresses.
    m.lib.schedule(0)
    for i,peers in m.remote.items():
        local=[]
        for j,offset in enumerate((6,7,11,12)):
            loc=21*i+offset
            w=m.refs[loc]
            if w is None:
                local.append(None)
                continue
            assert peers[j] is w.upper
            if bool(flags&(1<<j))!=hasattr(w,'original_shape'):
                convert=compact_tensor if flags&(1<<j) else expand_tensor
                v=convert(w)
                v.upper=convert(w.upper)
                v.workspace=w.workspace
                v.stripe=getattr(w,'stripe',0)
                m.refs[loc]=v
                peers[j]=v.upper
            local.append(m.refs[loc])
        assert not m.lib.load_core(i,pointers(local))
        m.lib.set_peer(i,pointers(peers))
    sync()
    assert not m.lib.compact_flags(flags)
    m.lib.capture(1)
    torch.cuda.empty_cache()
    print('coded',flags,memory_stats(),flush=True)

class Reassembled(bg.Gather):
    def sharded(self,w):
        return not hasattr(w,'original_shape') and super().sharded(w)

    def start(self,d):
        if self.head[d]==len(self.queue[d]):return
        w=self.queue[d][self.head[d]]
        if not hasattr(w,'original_shape'):return super().start(d)
        s=self.streams[d]
        n=w.numel()//13*16
        assert w.workspace.numel()>=2*n
        s.wait_stream(torch.cuda.current_stream(d))
        with torch.cuda.stream(s):
            call(library('prof/storage').restore_dense,w.stripe,n//8,w,
                 C.c_void_p(w.upper.data_ptr()),w.workspace)

    def mm(self,x,w):
        if not hasattr(w,'original_shape'):return super().mm(x,w)
        d=w.device.index
        assert w is self.queue[d][self.head[d]]
        torch.cuda.current_stream(d).wait_stream(self.streams[d])
        full=w.workspace[:2*(w.numel()//13*16)].view(-1,w.original_shape[-1])
        result=product(x,full.T,out_dtype=torch.float32)
        self.head[d]+=1
        self.start(d)
        return result

bg.Gather=wg.Gather=Reassembled
