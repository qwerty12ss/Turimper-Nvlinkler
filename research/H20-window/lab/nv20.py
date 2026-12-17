"""One private H18 TP rank. Only U/V on the exact eight-row verification graph."""
import torch,ctypes as ct,os
from pathlib import Path
active_event=side=gate=out=history=None
lib=ct.CDLL(str(Path(__file__).with_name('join.so')))
P,I=ct.c_void_p,ct.c_int
joined=lib.joined
joined.argtypes=[P]*6+[I]+[P]*9+[I,P]
joined.restype=I
def enabled():
    import window18
    return window18.arm in ('U','V') and torch.cuda.is_current_stream_capturing()
def extended():
    return enabled() and not os.getenv('NV20_NO_JOIN')
def mark(k):
    import window18
    window18.count[k]+=1
def stage(layer,shared,g):
    global side,gate
    assert (side,gate,active_event,out)==(None,None,None,None)
    assert shared.shape==(8,2048) and g.shape==(8,1) and shared.dtype==g.dtype==torch.float16
    assert shared.is_contiguous() and g.is_contiguous() and shared.device==g.device
    side,gate=shared,g
    mark('Jstage')
    return shared
def event(ev):
    global active_event
    if side is not None:
        assert active_event is None
        active_event=ev
def down(plan,mapped,off,args):
    global out
    assert active_event is not None and gate is not None and side is not None and out is None
    active_event.wait(torch.cuda.current_stream())
    out=args[-1]
    mark('Jdown')
    return joined(gate.data_ptr(),side.data_ptr(),None,plan[0].data_ptr(),plan[1].data_ptr(),mapped.data_ptr(),off,
                  *(a.data_ptr() for a in args),None,1,torch.cuda.current_stream().cuda_stream)
def finish(a,b):
    global active_event,side,gate,out
    if out is None:
        assert side is None
        return a+b
    assert side.data_ptr()==a.data_ptr() and out.data_ptr()==b.data_ptr()
    assert a.dtype==b.dtype==torch.float16 and a.shape==b.shape==(8,2048)
    active_event=gate=side=out=None
    mark('Jadd')
    return b
def save(state,x,hist,tokens,indices,offsets):
    global history
    assert history is None and state.stride()[1:]==(1,4096) and x.stride(1)==1
    history=(state,x,hist,tokens,indices,offsets)
def launch(hist,weight,tree,A,bias,a,b,indices,prev,terms,sr,scale):
    global history
    from conv19 import combined
    st,x,check,n,ids,ho=history
    assert check.data_ptr()==hist.data_ptr() and n.data_ptr()==prev.data_ptr() and ids.data_ptr()==indices.data_ptr()
    combined[(33,)](st,x,hist,weight,tree,A,bias,a,b,indices,prev,terms,terms[-18:].view(torch.int64),ho,
                    sr,a.stride(0),b.stride(0),st.stride(0),x.stride(0),scale,4,num_warps=16,num_stages=1)
    history=None
    mark('K4')
def check(key,counts):
    if key not in ('U','V'):return
    assert history is None and active_event is None and out is None and side is None and gate is None
    if not os.getenv('NV20_NO_K4'):assert counts['K4']==30,counts
    if not os.getenv('NV20_NO_JOIN'):assert all(counts[k]==38 for k in ('Jdown','Jstage','Jadd')),counts
