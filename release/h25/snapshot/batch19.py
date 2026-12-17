from pathlib import Path
import ctypes as C,torch,hcfast as ref,hc19 as api
P=C.c_void_p
I=C.c_int
class Desc(C.Structure):
    _fields_=[('w',P),('meta',P),('mask',P),('status',P),('n',I),('k',I),('cap',I)]
run=C.CDLL(str(Path(api.__file__).with_name('libbatch19.so'))).batch19
run.argtypes=[I,C.POINTER(Desc),I,P,P];run.restype=I
def bind():
    global descr
    p=api.p
    descr=(Desc*len(ref.weights))()
    for i,w in enumerate(ref.weights):
        meta,mask=api.infos[p(w)]
        descr[i]=Desc(p(w),p(meta),p(mask),p(api.status[i]),*w.shape,len(mask))
def transform(want):
    assert want!=api.packed and not torch.cuda.is_current_stream_capturing()
    if want:api.status.zero_()
    ref.check(run(int(not want),descr,len(descr),api.p(api.temp),ref.stream()))
    if want and api.status[:,1].any().item():raise ValueError('HC19 mask overflow')
    api.packed=want
    ref.packed=want
