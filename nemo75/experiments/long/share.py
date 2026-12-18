"""Small suffixes have less activation traffic than weight traffic.
Evaluate splitting dense output rows on both cards with fixed reduction order."""
from batch.gather import Gather
from batch.stable import product
from types import SimpleNamespace
import batch.gather as bg
from contextlib import contextmanager
import hashlib

class Share(Gather):
    def __init__(self,m,blocks,mode):
        self.mode=mode
        if not hasattr(m,'transfer_streams'):
            m.transfer_streams=[torch.cuda.Stream(device=d) for d in (0,1)]
        super().__init__(SimpleNamespace(refs=[w for w in m.refs if not self.sharded(w)],
                transfer_streams=m.transfer_streams),blocks)
    def sharded(self,w):
        if not hasattr(w,'upper'):return False
        stripe=getattr(w,'stripe',0)
        if stripe==12:return False
        return self.mode==1 or (self.mode==2 and stripe==0) or (self.mode==3 and stripe==11)
    def mm(self,x,w):
        if not self.sharded(w):return super().mm(x,w)
        remote=x.to(w.upper.device,non_blocking=True)
        a=product(x,w.T,torch.float32)
        b=product(remote,w.upper.T,torch.float32).to(w.device,non_blocking=True)
        if getattr(w,'stripe',0)==11:
            return torch.stack([t.view(len(x),-1,8) for t in (a,b)],2).reshape(len(x),-1)
        return torch.cat((a,b),1)

@contextmanager
def shared(mode):
    orig=bg.Gather
    if mode:bg.Gather=lambda m,blocks,*args: Share(m,blocks,mode)
    try:yield
    finally:bg.Gather=orig

def share_measure(sizes=(1,4,16,64,256,512,1024,1337,2048),reps=3,variants=(0,1,2,3)):
    text=fixed_input(session,here,4,4050)
    tok=session.encode(text,'low')
    data=[]
    session.prefix=None
    session.auto_slots=None
    session.wave_order=None
    change(320)
    m.place(m.prior)
    for rep in range(reps):
        for n in sizes:
            ref=None
            for mode in variants[::1 if rep%2==0 else -1]:
                with shared(mode):
                    sync()
                    t0=time.perf_counter()
                    first,_=session.prompt(tok[:n+1],True,128)
                    sync()
                    dt=time.perf_counter()-t0
                    sig=signature_of_prefix(session)
                    if ref is None:ref=sig
                    diff=[k for k in sig if sig[k]!=ref[k]]
                    session.prefix=None
                    result=dict(mode=mode,n=n,rep=rep,ttft_ms=round(dt*1000,3),
                                tps=round((n+1)/dt,3),first=first,different=diff,
                                output=sig['logits'])
                    data.append(result)
                    print('share',rep,n,mode,round(dt*1000,2),first,diff,flush=True)
                    (here/'experiments/long/share.json').write_text(json.dumps(data,indent=2))
    cache.check(True)
    return data

share_results=share_measure()
