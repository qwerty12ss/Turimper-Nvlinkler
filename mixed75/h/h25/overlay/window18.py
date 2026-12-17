"""Private H15 lab, TP2, one active sequence. b/s and B/S replicate U/V with local changes."""
import json,torch,ctypes as C
from pathlib import Path
import static15 as st,hcfast
from collections import Counter
P=C.c_void_p
I=C.c_int
base=Path(__file__).parent
cfg=json.loads((base/'window18.json').read_text())
ptr=hcfast.ptr
check=hcfast.check
fuse=C.CDLL(str(base/'fuse18.so')).fuse18
fuse.argtypes=[I]+[P]*6+[I,P];fuse.restype=I
hf=C.CDLL(str(base/'head18.so')).h18
hf.argtypes=[I]+[P]*6;hf.restype=I
layers=[]
count=Counter()
arm='A'
active='A'
packed=False
heads={}
def capture(key):
    global arm
    arm=key
    count.clear()
    return dict(b='U',s='V',B='U',S='V').get(key,key)
def report(key):
    print('Window18',key,dict(count),flush=True)
    import nv20
    nv20.check(key,count)
df=C.CDLL(str(base/'dense19.so')).d19
df.argtypes=[I]+[P]*7+[I,P]
df.restype=I
def spec(k):
    if k in ('U','V'):return cfg['a']
    return cfg.get('a' if k in ('b','s') else 'b' if k in ('B','S') else 'base',{})
def pack(enable):
    global packed,active
    if not enable:
        if live is not None:transform(live,True)
        active='A'
    if packed==enable:return
    assert not torch.cuda.is_current_stream_capturing()
    stream=hcfast.stream()
    if enable:status.zero_()
    for i,(name,w,meta,side) in enumerate(layers):
        n,k=w.shape
        z=temp[:w.numel()*3//4 if enable else w.numel()]
        check(st.pre(0 if enable else 1,1,ptr(w),ptr(z),ptr(meta),ptr(side),ptr(status[i]),len(side),n,k,stream))
        w.view(-1)[:z.numel()].copy_(z)
    if enable and layers and status[:,1].any().item():raise RuntimeError('invalid P12 weight')
    packed=enable
def start():
    global active
    import wide
    active=wide.graph14_key
    import hc19
    assert hc19.packed==bool(spec(active).get('hc19',False)),(active,hc19.packed)
    pack(any(name in spec(active) for name,*_ in layers))
    active=wide.graph14_key
def mul(run,x,w,meta,side):
    n=len(w)
    y=x.new_empty((8,n))
    stream=hcfast.stream()
    j=int(run[1:])
    if run.startswith('d'):
        assert (n==124160 and j==48) or (n in (5248,6144) and j==4) or (n==2048 and j==13)
        z=torch.empty_like(x) if j==48 else None
        check(df(j,ptr(x),ptr(z),ptr(w),ptr(meta),ptr(side),ptr(head_flags),ptr(y),n,stream))
    elif run.startswith('s'):
        check(st.gemm(j%16,ptr(x),ptr(w),ptr(meta),ptr(side),ptr(y),n,2048,j//16,0,stream))
    else:
        assert n==124160 and run.startswith('h')
        z=torch.empty_like(x) if (j&8) else None
        check(hf(j,ptr(x),ptr(z),ptr(w),ptr(meta),ptr(y),stream))
    return y
def linear(name,orig,meta,side):
    def impl(mod,x,w,bias):
        if name in spec(arm) and torch.cuda.is_current_stream_capturing():
            assert bias is None and x.shape==(8,2048) and x.dtype==w.dtype and x.is_contiguous()
            count[name]+=1
            return mul(spec(arm)[name],x,w,meta,side)
        if packed:
            assert not torch.cuda.is_current_stream_capturing()
            z=w.view(-1)[:w.numel()*3//4].view(len(w),1536)
            return orig(mod,x,st.unpack(z,meta,side,1),bias)
        return orig(mod,x,w,bias)
    return impl
live=None
mirror=None
def storehead(w):
    assert w.shape==(124160,2048) and w.is_contiguous()
    z=w.flatten()[:w.numel()*3//4].view(len(w),1536)
    meta=w.new_empty((len(w),16),dtype=torch.int16)
    for i in range(0,len(w),2048):
        zz,m,side=st.pack(w[i:i+2048],1)
        meta[i:i+2048].copy_(m.view(-1,16))
    assert meta.min().item()>=0
    global head_flags
    head_flags=torch.empty(len(w)//16,dtype=torch.int32,device=w.device)
    shifts=torch.arange(32,device=w.device)
    for i in range(0,len(w),2048):
        v=(meta[i:i+2048].view(-1,16,2,8)!=0).any(3).transpose(1,2).reshape(-1,32)
        head_flags[i//16:i//16+len(v)].copy_((v.long()<<shifts).sum(-1).int())
    heads[ptr(w)]=(z,meta,side)
def transform(w,dense):
    global live,mirror
    import k7_routes
    b=k7_routes.borrow
    assert not b.active and ptr(b.head)==ptr(w)
    z,meta,side=heads[ptr(w)]
    if not dense and mirror is None:
        from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
        assert b.pin.is_pinned() and b.pin.shape==w.shape
        mirror=get_accelerator_view_from_cpu_tensor(b.pin)
    chunks=range(0,len(w),6144)
    for i in (reversed(chunks) if dense else chunks):
        a,b2=(z,w) if dense else (w,z)
        src=a[i:i+6144];dst=b2[i:i+6144]
        m=meta[i:i+6144]
        t=temp[:dst.numel()]
        check(st.pre(int(dense),1,ptr(src),ptr(t),ptr(m),ptr(side),ptr(status[-1]),len(side),len(src),2048,hcfast.stream()))
        dst.copy_(t.view_as(dst))
    live=None if dense else w
def learn(d7,out,num):
    if live is None:return d7.learn(out,num)
    old=d7.head_weight
    assert ptr(old)==ptr(live) and not torch.cuda.is_current_stream_capturing()
    try:
        d7.head_weight=mirror
        return d7.learn(out,num)
    finally:d7.head_weight=old
def maybehead(call,m,x,b):
    run=spec(active).get('head')
    if run and x.shape==(8,2048) and b is None and x.dtype==torch.half:
        assert x.is_contiguous() and not torch.cuda.is_current_stream_capturing()
        if live is None:transform(m.weight.detach(),False)
        return mul(run,x,*heads[ptr(m.weight)])
    if live is not None:transform(live,True)
    return call(m,x,b)
def install(model):
    import hc19
    hc19.setup()
    import batch19
    batch19.bind()
    global temp,flags,partial,status
    names={'in_proj_qkvz':'qkvz','qkv_proj':'qsa','out_proj':'out','o_proj':'out'}
    shape={'qkvz':6144,'out':2048,'qsa':5248}
    assert not layers
    for name,m in model.named_modules():
        label=names.get(name.split('.')[-1])
        if not label or '.layers.' not in name or not any(label in spec(k) for k in ('B','b')):continue
        if not ('.linear_attn.' in name or '.self_attn.' in name):continue
        w=m.weight.detach()
        if w.shape!=(shape[label],2048):continue
        assert w.is_cuda and w.dtype==torch.half and w.is_contiguous()
        assert label in spec('B') or not any(x in spec('B') for x in shape)
        assert label in spec('b') or not any(x in spec('b') for x in shape)
        z,meta,side=st.pack(w,1)
        m.quant_method._gemm_impl=linear(label,m.quant_method._gemm_impl,meta,side)
        layers.append((label,w,meta,side))
    assert len(set(ptr(w) for _,w,*_ in layers))==len(layers)
    temp=torch.empty(6144*2048,device='cuda',dtype=torch.half)
    status=torch.zeros((len(layers)+1,2),device='cuda',dtype=torch.int32)
    flags=torch.zeros(32,device='cuda',dtype=torch.int32)
    partial=torch.empty(272*64,device='cuda',dtype=torch.half)
    if any('head' in spec(k) for k in ('B','b')):
        [(name,w)]=[(name,w) for name,w in model.named_parameters() if name.endswith('lm_head.weight')]
        storehead(w.detach())
    print('Window18 verified',dict(Counter(name for name,*_ in layers)),len(heads),flush=True)
def hc(m,xn):
    if spec(arm).get('hc19',False):
        import hc19
        count['hc']+=1
        return hc19.call(m,xn)
    n=hcfast.dlayer(m).weight.shape[0]
    low=xn.new_empty((8,256))
    inj=xn.new_empty((8,4)) if n>256 else None
    check(fuse(spec(arm)['hc'],ptr(xn),ptr(hcfast.dlayer(m).weight),ptr(partial),ptr(flags),ptr(low),ptr(inj),n,hcfast.stream()))
    count['hc']+=1
    return hcfast.up(low,m.input_mix_weight_up.weight,xn,hcfast.UP),inj
