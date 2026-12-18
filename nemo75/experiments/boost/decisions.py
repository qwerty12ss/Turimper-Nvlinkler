load('transport')
from decode.runtime import Speculation
def choose(which):
    sync()
    sp=s.spec
    v=sp.verifier
    m.lib.bind_picks.restype=C.c_char_p
    if not hasattr(v,'host_ids'):
        v.host_ids=torch.empty(12,pin_memory=True,dtype=torch.int32)
    error=m.lib.bind_picks(C.c_void_p(v.host_ids.data_ptr()) if which else None)
    if error:raise RuntimeError(error)
    if which:
        scope={}
        src=(root/'decode/runtime.py').read_text()
        start=src.index('            pred = v.logits')
        end=src.index('            # Each prediction',start)
        src=src[:start]+'''            published=v.host_ids.tolist()
            pred=published[:depth+1]
            guesses=published[7:7+depth]
            if parity_check:
                assert pred==v.logits[:depth+1].argmax(-1).tolist()
                assert guesses==v.tokens[1:depth+1].tolist()
'''+src[end:]
        scope['parity_check']=which==2
        exec(src,scope)
        sp.decode=scope['Speculation'].decode.__get__(sp)
    elif 'decode'in sp.__dict__:del sp.decode
def compare_windows(text,tag,limit=512):
    ctrl=observe(text,0,limit)
    data=[]
    for i,(kernel,host) in enumerate([(3,0),(3,1),(4,1),(4,0),(4,0),(4,1),(3,1),(3,0)]):
        panel(kernel);choose(host)
        for depth in ([2,5] if i%2==0 else [5,2]):
            r=observe(text,depth,limit)
            assert r['sha256']==ctrl['sha256']
            data.append(dict(panel=kernel,native=host,**r))
            (lab/(tag+'.json')).write_text(json.dumps(dict(greedy=ctrl,rows=data),indent=2))
    print(tag,free(),m.resident_average)
def check_picks(text,short=True):
    load('fixed')
    choose(2)
    ctrl=observe(text,0,256)
    decode.cost.CostPolicy=Fixed
    try:
        for i in range(1,6):
            r=observe(text,i,256)
            assert ctrl['sha256']==r['sha256']
    finally:
        decode.cost.CostPolicy=stock
        choose(0)
    print('full argmax parity',time.strftime('%T'))
