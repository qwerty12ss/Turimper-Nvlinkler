from statistics import median
import copy
from engine import pointers
def newlib(path):
    p=copy.copy(s.spec.draft)
    p.lib=C.CDLL(str(out/path))
    for k in ['draft_init','propose','extend_draft','draft_parallel','draft_prior','begin_history']:
        getattr(p.lib,k).restype=C.c_char_p
    prior=(C.c_ubyte*262144)()
    for token in json.loads((root/'results/shortlist.json').read_text()):prior[token]=1
    assert not p.lib.draft_prior(prior)
    p.configure(2)
    return p
origin=s.spec.draft
alternate=newlib('proposal.so')
def swap(conf=None):
    if not conf:
        s.spec.draft=origin
        return
    s.spec.draft=alternate
    fixed,width,precise,bonus,history,*more=conf
    alternate.lib.settings(fixed,width,precise,C.c_float(bonus),C.c_float(history))
    alternate.configure(more[0] if more else 2)
variants=[None,(8192,8192,1,4,6),(4096,4096,0,4,6),(6144,2048,0,4,6),(8192,4096,0,4,6),(4096,4096,0,7,10),(8192,8192,0,4,6,0),None]
def sweep(text,tag,configs=variants,limit=384,depth=5,mode="cost"):
    data=[]
    s.request_profile=True
    try:
        for i,conf in enumerate(configs):
            swap(conf)
            r=observe(text,depth,limit,mode)
            if data:assert r['sha256']==data[0]['sha256']
            p=r['mtp_profile']
            k=[v[2] for v in p if v[0]==1]
            print(conf,r['mtp_proposed_at'],r['mtp_accepted_at'],r['mtp_window_ms'],round(median(k)) if k else '-',flush=True)
            data.append(dict(settings=conf,**r))
            (lab/(tag+'.json')).write_text(json.dumps(data))
    finally:
        s.request_profile=False
        swap()
