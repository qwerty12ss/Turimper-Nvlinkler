import torch as t,ctypes as c,json
from functools import lru_cache
K=832
class Plan:
    def __init__(self,path,device):
        self.fn=c.CDLL(str(path)).partition
        self.fn.argtypes=[c.c_void_p]*4+[c.c_int,c.c_void_p]
        z=self.buffer=t.empty(99*K+2,device=device,dtype=t.int32)
        self.big=z[:64*K],z[97*K:98*K],z[-2:-1]
        self.small=z[64*K:96*K],z[98*K:99*K],z[-1:]
    def run(self,rows,exp,num,threshold=32):
        assert rows.numel()<=64*K and num.numel()==1 and rows.data_ptr()%16==0
        assert all(x.dtype==t.int32 and x.is_contiguous() and x.device==self.buffer.device for x in (rows,exp,num))
        assert not self.fn(rows.data_ptr(),exp.data_ptr(),num.data_ptr(),self.buffer.data_ptr(),threshold,t.cuda.current_stream().cuda_stream)
@lru_cache(None)
def tune(s,m,n,warp,ctas):
    q=next(c for lo,hi,c in json.loads(s) if lo<36864<=hi)
    assert q['block_shape']==[64,256,32] and not q['use_stream_k'] and not q['use_f16_accum']
    q=dict(q,block_shape=[m,n,32],warp_shape=[m,warp,32],num_ctas_per_sm=ctas)
    return json.dumps([[0,1073741824,q]])

def attach(cfg,rank):
    import pp20
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingIndexedExperts as Cls
    old=Cls.humming_forward
    mode=cfg['moe24']
    audit=bool(cfg.get('audit'))
    check=bool(cfg.get('shadow20'))
    current=None
    bad=[]
    counts=[0,0]
    stats=[]
    seen=set()
    if not hasattr(pp20,'plan24'):
        pp20.plan24=Plan(pp20.ROOT/'partition.so',t.device('cuda',t.cuda.current_device()))
    plan=pp20.plan24
    parallel=bool(mode&4)
    if parallel and not hasattr(pp20,'aux24'):pp20.aux24=t.cuda.Stream()
    if parallel:aux=pp20.aux24
    reuse=mode==13
    profiles=None
    if reuse:
        if not hasattr(pp20,'events24'):pp20.events24=t.cuda.Event(),t.cuda.Event()
        ready,done=pp20.events24
    def run(self,sub,**kw):
        nonlocal current,profiles
        if reuse and sub=='w2':return old(self,sub,**kw)
        x=kw['inputs'];dst=kw['outputs']
        first=sub=='w13'
        if audit and x.size(0)>=4608 and (sub,x.size(0)) not in seen:
            print("MoEshape",rank,sub,list(x.shape),kw.get("valid_shape_m"),kw.get("top_k"),kw["sorted_ids"].numel(),flush=True)
            seen.add((sub,x.size(0)))
        if (sub not in ('w13','w2') or kw.get('valid_shape_m')!=36864 or
            x.shape!=((4608,2048) if first else (36864,256)) or x.dtype!=t.float16
            or dst.dtype!=t.float16 or kw['top_k']!=(8 if first else 1)
            or t.cuda.is_current_stream_capturing()):
            return old(self,sub,**kw)
        data=tuple(kw[key] for key in ('sorted_ids','expert_ids','num_tokens_padded'))
        if first:
            assert current is None
            if not reuse:current=data
            plan.run(*data,threshold=0 if mode&8 and not reuse else 32)
            if audit:stats.append(t.cat([data[2].view(-1),plan.big[2],plan.small[2]]))
        else:
            assert current is not None and all(x.data_ptr()==y.data_ptr() for x,y in zip(current,data))
            current=None
        counts[int(not first)]+=1
        if not (mode & (1 if first else 2)):return old(self,sub,**kw)
        if check:
            other=dst.clone()
            old(self,sub,**kw)
            kw['outputs']=other
        profile=kw['tuning_config']
        small=(32,128,32,3)
        if parallel:
            main=t.cuda.current_stream()
            if reuse:
                ready.record(main);aux.wait_event(ready)
            else:aux.wait_stream(main)
        if profiles is None or not reuse:
            profiles=((plan.big,tune(profile,64,256,64,2)),(plan.small,tune(profile,*small)))
        for group,config in profiles:
            kw['sorted_ids'],kw['expert_ids'],kw['num_tokens_padded']=group
            kw['tuning_config']=config
            if parallel and group is plan.small:
                with t.cuda.stream(aux):
                    old(self,sub,**kw)
                if reuse:
                    done.record(aux);main.wait_event(done)
                else:main.wait_stream(aux)
            else:
                old(self,sub,**kw)
        if check:bad.append((dst.view(t.int16)!=other.view(t.int16)).any())
        return dst
    Cls.humming_forward=run
    def close():
        Cls.humming_forward=old
        assert current is None and (counts[0]==counts[1] or reuse)
        if audit or check:
            diff=int(t.stack(bad).sum()) if bad else 0
            print('MoE24',rank,mode,*counts,len(bad),diff,flush=True)
            if stats:
                import numpy as np
                z=t.stack(stats).cpu().numpy()
                assert np.all(z[:,0]==z[:,1]+2*z[:,2])
                np.savetxt(pp20.ROOT/('moe24-'+cfg['name']+'-'+str(rank)+'.csv'),z,fmt='%i',delimiter=',',header='original,m64,m32',comments='')
            assert not diff
    return close
DUAL24=True
EVENTS24=True
