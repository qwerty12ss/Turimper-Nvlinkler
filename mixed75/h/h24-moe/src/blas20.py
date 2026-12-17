"""One fixed Lt descriptor set per worker. Uses the caller stream only."""
import ctypes as c
import torch as t
import pp20
def setup():
    lib=c.CDLL(str(pp20.ROOT/'lt20.so'))
    p=c.c_void_p
    lib.prepare.argtypes=[c.c_int]*3+[c.c_size_t];lib.gemm20.argtypes=[c.c_int]+[p]*4+[c.c_size_t,p]
    lib.required20.restype=c.c_size_t
    num=lib.prepare(2304,6144,2048,16*1024**2)
    for i in range(num):
        info=(c.c_int*5)()
        if lib.desc20(i,info)==0 and list(info)==[5,20,1,0,0]:
            return lib,i,lib.required20(i),{}
    return lib,-1,0,{}
def attach(cfg,rank):
    from torch.distributed import _symmetric_memory as sym
    orig=sym._fused_all_gather_matmul_impl
    if not hasattr(pp20,'lt'):pp20.lt=setup()
    lib,i,cap,work=pp20.lt
    bad=[]
    count=0
    check=bool(cfg.get('shadow20',False))
    def impl(mm,A,Bs,*args,**kw):
        if (i<0 or A.shape!=(2304,2048) or len(Bs)!=1 or Bs[0].shape!=(2048,6144)
                or Bs[0].stride()!=(1,2048) or A.dtype!=t.float16 or Bs[0].dtype!=A.dtype
                or not A.is_contiguous() or t.cuda.is_current_stream_capturing()):
            return orig(mm,A,Bs,*args,**kw)
        def run(x,b,*,out):
            nonlocal count
            if (not x.is_contiguous() or not out.is_contiguous() or x.shape!=A.shape or out.shape!=(2304,6144)
                or out.dtype!=x.dtype or x.dtype!=t.float16 or b.stride()!=(1,2048)
                or (x.data_ptr()|b.data_ptr()|out.data_ptr())%16):return mm(x,b,out=out)
            stream=t.cuda.current_stream().cuda_stream
            if stream not in work:work[stream]=t.empty(cap,dtype=t.uint8,device=x.device)
            target=t.empty_like(out) if check else out
            rc=lib.gemm20(i,x.data_ptr(),b.data_ptr(),target.data_ptr(),work[stream].data_ptr(),cap,stream)
            if rc:raise RuntimeError(rc)
            count+=1
            if check:
                mm(x,b,out=out)
                bad.append((out.view(t.int16)!=target.view(t.int16)).any())
            return out
        if pp20.mode&32768:
            import hc14
            assert not hc14.pending
            full=hc14.gather(A)
            z=t.empty((4608,6144),device=A.device,dtype=A.dtype)
            for j in (rank,rank^1):
                run(full.narrow(0,j*2304,2304),Bs[0],out=z.narrow(0,j*2304,2304))
            if check:
                ref,outs=orig(mm,A,Bs,*args,**kw)
                bad.append((ref.view(t.int16)!=full.view(t.int16)).any()|(outs[0].view(t.int16)!=z.view(t.int16)).any())
                return ref,outs
            return full,[z]
        return orig(run,A,Bs,*args,**kw)
    sym._fused_all_gather_matmul_impl=impl
    def close():
        sym._fused_all_gather_matmul_impl=orig
        if pp20.track:print('PP20 K',rank,count,int(t.stack(bad).sum()) if bad else 0,i,cap,flush=True)
    return close
