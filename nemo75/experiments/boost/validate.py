"""Private A/B verification. The cold control decodes using the greedy one-row path."""
load('measure')
import batch.index as index_module
from batch.group import library
from statistics import median
import hashlib
def candidate_rank(enabled=True):
    compiled=C.CDLL(str(out/'rank.so')) if enabled else None
    index_module.library=lambda name:compiled if name=='rank' and compiled is not None else library(name)
def panel(mode):
    sync()
    m.lib.expert_panels.restype=C.c_char_p
    error=m.lib.expert_panels(mode)
    if error:raise RuntimeError(error)
def paired(text,tag,limit=512):
    ctrl=observe(text,0,limit,fresh=True)
    data=[]
    for j,k in enumerate([1,3,3,1]):
        panel(k)
        for depth in ([5,2] if j%2 else [2,5]):
            r=observe(text,depth,limit)
            assert r['sha256']==ctrl['sha256']
            data.append(dict(panel=k,**r))
            (lab/(tag+'.json')).write_text(json.dumps(dict(greedy=ctrl,rows=data),indent=2))
    panel(3)
def suite(cases,tag,limit=512,continued=False,policies=('cost',),exact=False):
    data=[]
    for j,(n,i) in enumerate(cases):
        text=prompt(n,i)
        if not continued or j:s.prefix=None
        h=hashlib.sha256(text.encode()).hexdigest()
        order=[1,2,3,4,5] if j%2==0 else [5,4,3,2,1]
        control=None
        for depth,policy in [(0,'cost')]+[(d,policy) for policy in policies for d in order]:
            r=observe(text,depth,limit,mode=policy)
            assert r['input_tokens']==n
            if control is not None:
                assert r['cached']==n
                assert r['sha256']==control,(j,n,i,r['sha256'],control)
            else:
                control=r['sha256']
                if not continued or j:assert r['cached']==0
            if exact:
                prev=lab/('replay_'+str(n)+'_'+str(i)+'.json')
                if prev.exists():
                    saved=json.loads(prev.read_text())['control']
                    if saved['output_tokens']==r['output_tokens']:assert saved['sha256']==control
            data.append(dict(id=i,position=j,prompt_hash=h,slots=m.resident_average,cut=s.spec.mirror.cut,free=free(),**r))
            (lab/(tag+'.json')).write_text(json.dumps(data,indent=2))
        sync()
        m.residency.check()
        print('checked',n,i,free(),m.resident_average,s.spec.draft.index.kv.device,flush=True)
    return data
candidate_rank()
