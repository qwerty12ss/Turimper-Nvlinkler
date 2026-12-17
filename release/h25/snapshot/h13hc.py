"""SM75 HC Turing reversible transform. Single stream prefill, isolated packing stream."""
import torch, hcfast
side=None
keep=False
old=hcfast.eager
def useweight(m,scratch,call,*args):
    # Preserve the module and its original dispatch including fused paths.
    # This never runs in capture or on the graph path. Keep Parameter identity.
    w=m.weight
    orig=w.data
    n,k=orig.shape
    decoded=scratch[:orig.nbytes].view(orig.dtype).reshape(orig.shape)
    hcfast.check(hcfast.codec(1,hcfast.ptr(orig),hcfast.ptr(decoded),n,k,None,hcfast.stream()))
    try:
        w.data=decoded
        result=call(*args)
    finally:
        w.data=orig
    return result
def eager(m,xn):
    if not keep:return old(m,xn)
    import k7_routes
    assert k7_routes.borrow.active and hcfast.packed
    assert not torch.cuda.is_current_stream_capturing() and hcfast.stream()==k7_routes.borrow.stream
    scratch=k7_routes.pool.plane_tmp
    low,inj=useweight(hcfast.dlayer(m),scratch,m._down_and_inject,xn)
    out=useweight(m.input_mix_weight_up,scratch,m._up_gate_mix,low,xn)
    return out,inj
hcfast.eager=eager
def begin(p,b,mode,n,c):
    global side,keep,invalid,temp
    if mode>=3 and side is None:
        side=torch.cuda.Stream()
        invalid=torch.empty((1,),device='cuda',dtype=torch.int32)
        assert len(hcfast.weights)==162 and all(hcfast.xeligible(w) for w in hcfast.weights)
        temp=torch.empty(max(w.numel() for w in hcfast.weights)*13//16,device='cuda',dtype=torch.float16)
    keep=bool(mode==4 and hcfast.packed and n>0 and n<=c)
    if keep:
        required=max(w.nbytes for w in hcfast.weights)
        if p.plane_tmp.numel()<required:
            p.plane_tmp=torch.empty(required,dtype=torch.uint8,device='cuda')
    else:hcfast.layout(False)
    return keep
def handoff(p,b,end,seed,mark):
    global keep
    main=torch.cuda.current_stream()
    pack=not hcfast.packed
    if pack:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            mark('pack_start')
            invalid.zero_()
            for w in hcfast.weights:
                n,k=w.shape
                z=temp[:w.numel()*13//16]
                hcfast.check(hcfast.codec(0,hcfast.ptr(w),hcfast.ptr(z),n,k,hcfast.ptr(invalid),hcfast.stream()))
                w.view(-1)[:z.numel()].copy_(z)
            mark('pack')
    else:mark('pack')
    keep=False
    try:
        end();mark('hot_end')
        seed();mark('seed')
        b.end_chunk();mark('head')
    finally:
        if pack:
            main.wait_stream(side)
            if invalid.item()!=0:raise ValueError('H13 HC transform failed')
            hcfast.packed=True
def finish(p,b,mode,pending):
    global keep
    keep=False
    if mode!=4 or pending<1:hcfast.layout(False)
