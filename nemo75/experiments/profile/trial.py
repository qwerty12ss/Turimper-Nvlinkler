import importlib
import batch.prefill as bp
importlib.reload(bp)
from collections import Counter
def trial(n=128,mode=0,details=True,text=None,name='divide'):
    m.reset()
    m.clear_hist()
    stages=[] if details else None
    ids=session.encode(text or ("На столе три красных яблока и две груши. "*(1+n//5)+" Сколько всего фруктов на столе?"),'low')
    ids=ids[:n]
    sync()
    t=time.perf_counter()
    bp.prefill(m,ids[:-1],mode,stages,name)
    v=m.step(ids[-1])
    sync()
    duration=time.perf_counter()-t
    assert torch.isfinite(m.logits).all(), 'non-finite'
    print('full',len(ids),round(duration,4),round(len(ids)/duration,1),v,round(m.hit_rate(),4),flush=True)
    if details:
        prev={}
        ms=Counter()
        for i,k,d,e in stages:
            key=(d,k.split('_')[0] if '_' in k else 'main')
            if k not in ('begin','local_start','peer_start'):ms[k]+=prev[key].elapsed_time(e)
            prev[key]=e
        print({k:round(v,1) for k,v in ms.items()})
    return v
def question(q,limit=96):
    m.reset()
    tokens=session.encode(q,'low')
    bp.prefill(m,tokens[:-1])
    out=[m.step(tokens[-1])]
    while out[-1]!=session.eos and len(out)<limit:
        out.append(m.step(out[-1]))
    vis=out[out.index(session.end)+1:] if session.end in out else []
    print(len(tokens),len(out),session.tok.decode(vis))
trial(64)
