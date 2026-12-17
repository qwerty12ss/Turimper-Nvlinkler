"""Static FP8 experts for the fixed 40x256 H10 split. No hot/cold state transitions."""
import ctypes as C
import torch, json, gc
from pathlib import Path
from cache_pool import check,stream
here=Path(__file__).resolve().parent
P=C.c_void_p
I=C.c_int

class Pool:
 def __init__(self,banks,root,rank,model):
    self.banks,self.root,self.rank=banks,root,rank
    self.cfg=json.loads((root/'env.json').read_text())
    assert int(self.cfg['Q4_INPUT_K'])==512 and self.cfg['HYBRID_EMBED']=='1'
    pre=json.loads((here/'profiles/512.json').read_text())['prefill']
    fmt=json.loads((here/'mix.json').read_text())['ids']
    self.cap=pre['cap']
    self.slots=sum(self.cap)
    assert self.slots==7168 and pre['full']==0 and len(banks)==40
    self.offset=[0]*40
    self.on_device=list(range(1,40))
    self.stage=self.helper=self.transfer=None
    self.ready=False
    self.hot=None
    self.mapped=[None]*40
    self.order=torch.tensor(pre['order'],device='cuda',dtype=torch.int32)
    assert self.order.shape==(40,256)
    self.inv=self.order.argsort(1).int().contiguous()
    self.layout={'cap':self.cap,'seed':[v[:n] for v,n in zip(pre['order'],self.cap)],'policy':'fixed-all'}
    for l,row in enumerate(pre['order']):
        assert sorted(row)==list(range(256))
        assert set(row[self.cap[l]:])==set(fmt[l]) and self.cap[l]+len(fmt[l])==256
        if l in (0,39):assert self.cap[l]==256 and row==list(range(256))
    self.lib=C.CDLL(str(here/'.build/libtransfer.so'))
    self.lib.transfer.argtypes=[P,P,I,P,I,P]
    self.idx=C.CDLL(str(here/'route75.so'))
    self.idx.static_index.argtypes=[P,P,I,P]
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    keys=('w13_weight','w2_weight')
    self.scales=[]
    for key in ('w13_weight_scale','w2_weight_scale'):
        ref=banks[0][key]
        assert ref.dtype==torch.float16 and ref.is_cuda and ref.is_contiguous()
        target=ref.new_empty((self.slots,*ref.shape[1:]))
        self.scales.append(target)
        off=0
        for l,n in enumerate(self.cap):
            dst=target[off:off+256]
            src=banks[l][key]
            assert src.shape==dst.shape and src.stride()==dst.stride() and src.dtype==dst.dtype
            torch.index_select(src,0,self.order[l,:n],out=dst[:n])
            src.data=dst
            assert src.data_ptr()==dst.data_ptr()
            off+=n
        assert off==self.slots
    assert sum(x.nbytes for x in self.scales)==168*2**20
    del ref,src,dst
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print('H11 scales alias ready',rank,168,flush=True)
    self.pool=tuple(torch.empty((self.slots,*banks[0][key].shape[1:]),device='cuda',dtype=banks[0][key].dtype) for key in keys)
    self.gemm={}
    self.prefill=self.gemm
    start=0
    for l,n in enumerate(self.cap):
        self.gemm[l]=tuple(plane[start:start+256] for plane in self.pool)
        assert all(w.shape[0]==256 for w in self.gemm[l])
        pairs=torch.tensor([[i,v] for i,v in enumerate(self.layout['seed'][l])],device='cuda',dtype=torch.int32)
        for key,dst in zip(keys,self.gemm[l]):
            src=banks[l][key]
            assert src.shape==dst.shape and src.stride()==dst.stride() and src.is_cuda and src.is_contiguous()
            check(self.lib.transfer(dst.data_ptr(),src.data_ptr(),src.stride(0)*src.element_size(),pairs.data_ptr(),n,stream()))
        start+=n
    torch.cuda.current_stream().synchronize()
    assert start==self.slots and sum(v.nbytes for v in self.pool)==10752*2**20
    (root/f'layout{rank}.json').write_text(json.dumps(self.layout))
    print('H11 static FP8 resident',rank,self.slots,'MiB',sum(v.nbytes for v in self.pool)//2**20,'LRU off',flush=True)
 def restore(self,weights=True): pass
 def seed(self):self.ready=True
 def select(self,l,impl,w1,w2,ids,logical,active,decoding,prepared=False):
    assert impl.quant_config.w1_scale.data_ptr()==self.banks[l]['w13_weight_scale'].data_ptr()
    assert impl.quant_config.w2_scale.data_ptr()==self.banks[l]['w2_weight_scale'].data_ptr()
    assert getattr(impl,'_stage_scales',None) is None
    if ids.shape[0]==8:
        # prepared => joint kernel has already produced physical IDs.
        # The first and last layers have an identity layout.
        assert prepared or l in (0,39)
        self.mapped[l]=logical
        return (l,*self.gemm[l])
    return (40+l,*self.gemm[l])
 def align(self,l,first,second):
    assert 40<=l<80
    l-=40
    if l in (0,39):return
    done=set()
    for kw in (first,second):
        ids=kw['expert_ids']
        ptr=ids.data_ptr()
        if ptr in done: continue
        assert ids.is_contiguous() and ids.dtype==torch.int32
        check(self.idx.static_index(self.inv[l].data_ptr(),ptr,ids.numel(),stream()))
        done.add(ptr)

class Prepool:
 def __init__(self,pool,borrow,chunks):
    self.p=pool
    self.split=False
    self.live=False
    self.full=0
    self.cap=pool.cap
    self.counts=torch.zeros((40,512),dtype=torch.int32,device='cuda')
 def enter(self):self.live=True
 def end(self):self.live=False
 def before(self,l,ids):return (40+l,*self.p.gemm[l])
 def after(self,l):pass
