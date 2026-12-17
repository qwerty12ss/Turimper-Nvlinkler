"""Private auxiliary H18 A/B. The caller must disable graph capture while packing."""
from pathlib import Path
import ctypes as C,torch,hcfast as ref
P=C.c_void_p
I=C.c_int
base=Path(__file__).parent
codec=C.CDLL(str(base/'hcpack.so')).pre19
codec.argtypes=[I,I]+[P]*5+[I]*3+[P]
codec.restype=I
run=C.CDLL(str(base/'hc.so')).hc19
run.argtypes=[I]+[P]*6+[I,P];run.restype=I
p=ref.ptr
infos={}
packed=False
def invoke(unpack,w,z,meta,mask,cnt=None):
    n,k=w.shape
    a,b=(z,w) if unpack else (w,z)
    ref.check(codec(int(unpack),1,p(a),p(b),p(meta),p(mask),p(cnt),len(mask),n,k,ref.stream()))
def setup():
    global status,temp
    ws=ref.weights
    assert len(ws)==162 and not infos
    status=ws[0].new_zeros((len(ws),2),dtype=torch.int32)
    temp=ws[0].new_empty(max(w.numel() for w in ws))
    mismatch=status.new_zeros(1)
    for i,w in enumerate(ws):
        n,k=w.shape
        assert w.is_contiguous() and (n,k) in [(272,8192),(256,8192),(8192,256)]
        z=temp[:w.numel()*3//4]
        meta=status.new_empty(w.numel()//128,dtype=torch.int16)
        mask=status.new_empty((2048,4))
        invoke(False,w,z,meta,mask,status[i])
        size,flag=status[i].tolist()
        assert flag==0 and 0<=size<=len(mask)
        mask=mask[:max(1,size)].clone()
        y=torch.empty_like(w)
        invoke(True,y,z,meta,mask)
        mismatch.add_((y.view(torch.int16)!=w.view(torch.int16)).any().to(torch.int32))
        infos[p(w)]=meta,mask
    assert not mismatch.item() and len(infos)==len(ws)
    print('H19 HC validated',len(ws),sum(a.nbytes+b.nbytes for a,b in infos.values()),flush=True)
def layout(want):
    global packed
    assert not torch.cuda.is_current_stream_capturing() and want!=packed
    if want:status.zero_()
    for i,w in enumerate(ref.weights):
        meta,mask=infos[p(w)]
        n=w.numel()
        length=n*3//4 if want else n
        src=w if want else temp[:n].view_as(w)
        z=temp[:length] if want else w
        invoke(not want,src,z,meta,mask,status[i] if want else None)
        w.view(-1)[:length].copy_(temp[:length])
    if want and status[:,1].any().item():raise ValueError('HC19 side buffer overflow')
    packed=want
    ref.packed=want
def decode(w):
    y=torch.empty_like(w)
    invoke(True,y,w,*infos[p(w)])
    return y
def call(m,x):
    wd=ref.dlayer(m).weight
    wu=m.input_mix_weight_up.weight
    l=x.new_empty((8,256));j=x.new_empty((8,4)) if len(wd)>256 else None
    y=x.new_empty((8,2048));s=ref.stream()
    a,b=infos[p(wd)]
    ref.check(run(0,p(x),p(wd),p(a),p(b),p(l),p(j),len(wd),s))
    a,b=infos[p(wu)]
    ref.check(run(13,p(l),p(wu),p(a),p(b),p(x),p(y),len(wu),s))
    return y,j
