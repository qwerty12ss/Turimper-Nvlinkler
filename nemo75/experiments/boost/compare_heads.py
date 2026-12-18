load('fixed')
from engine import pointers
import copy
from statistics import median
def clone(path):
    p=copy.copy(s.spec.draft)
    p.lib=C.CDLL(str(out/path))
    for k in ['draft_init','propose','extend_draft','draft_parallel','draft_prior','begin_history']:
        getattr(p.lib,k).restype=C.c_char_p
    prior=(C.c_ubyte*262144)()
    for token in json.loads((root/'results/shortlist.json').read_text()):prior[token]=1
    assert not p.lib.draft_prior(prior)
    p.configure(2)
    return p
original=s.spec.draft
balanced=clone('balanced.so')
def use_head(conf):
    if not conf:
        s.spec.draft=original
        return
    split,width,pr,boost=conf
    assert width in (4096,8192,16384)
    s.spec.draft=balanced
    assert balanced.lib.balance(split,width,C.c_float(pr),C.c_float(boost))==0
    balanced.configure(2)
def compare_heads(text,tag,limit=384):
    data=[]
    ctrl=observe(text,0,limit)
    a=(4096,8192,4,6)
    b=(6144,4096,4,6)
    c=(0,16384,4,6)
    d=(4096,8192,6,9)
    e=(4096,8192,2,10)
    s.request_profile=True
    try:
        for i,k in enumerate([None,a,b,c,d,e,a,None]):
            use_head(k)
            for depth in ([2,5] if i%2==0 else [5,2]):
                if depth==2:decode.cost.CostPolicy=Fixed
                else:decode.cost.CostPolicy=stock
                r=observe(text,depth,limit)
                assert r['sha256']==ctrl['sha256']
                times=r.pop('mtp_profile')[1:]
                if depth==2 and k==a:
                    assert [x[:2]+x[5:] for x in times]==fixed_ref
                if i==0 and depth==2:
                    fixed_ref=[x[:2]+x[5:] for x in times]
                timings={d:round(median([x[2] for x in times if x[0]==d]),1) for d in set(x[0] for x in times)}
                print(k,depth,r['mtp_accepted_at'],timings)
                data.append(dict(conf=k,us=timings,forced=depth==2,**r))
                (lab/(tag+'.json')).write_text(json.dumps(data,indent=2))
    finally:
        s.request_profile=False
        decode.cost.CostPolicy=stock
        use_head(None)
