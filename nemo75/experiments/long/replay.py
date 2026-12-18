"""A/B a fixed prompt state with fresh expert placement on every trial."""
import hashlib
from service import Session
from experiments.long.needle import generate

class Replay:
    def __init__(self,session,here,length,part=.65,limit=512):
        self.s=session
        self.limit=limit
        self.here=here
        text=generate(session,here,length-limit,part,garden=True)
        self.tokens=session.encode(text,'low')
        self.name=hashlib.sha256(text.encode()).hexdigest()
        self.m=m=session.model
        session.prefix=None
        m.reset()
        torch.cuda.empty_cache()
        sync()
        t=time.perf_counter()
        first,cached=session.prompt(self.tokens,True,limit)
        dt=time.perf_counter()-t
        assert not cached
        print("replay",len(self.tokens),round(dt,2),round(len(self.tokens)/dt,1),flush=True)
        self.prefix=session.prefix
        self.hist={i:x.cpu() for i,x in m.hist.items()}
        self.direct=None

    def start(self,scale=0,place=True):
        s=self.s
        m=self.m
        if place:m.place(m.prior)
        s.prefix=self.prefix
        first,n=s.prompt(self.tokens,True,self.limit)
        assert n==len(self.tokens)
        cache=m.residency
        for i,pair in cache.scores.items():
            value=torch.tensor(m.prior[str(i)],dtype=torch.int32)+(self.hist[i].float()*scale).int()
            for a in pair:a.copy_(value.clamp_max(1_000_000))
        sync()
        return [first]

    def once(self,scale=0,place=True,direct=False):
        m=self.m
        out=self.start(scale,place)
        a=time.perf_counter()
        fn=Session.decode.__get__(self.s) if direct else self.s.decode
        extra=fn(out,self.limit)
        dt=time.perf_counter()-a
        digest=hashlib.sha256(bytes(torch.tensor(out,dtype=torch.int32).numpy())).hexdigest()
        if self.direct is None:self.direct=digest
        assert digest==self.direct,digest
        stats=m.residency.check()
        row=dict(scale=scale,reset=place,direct=direct,profile=self.name,sha256=digest,generated=len(out),
                 tps=round((len(out)-1)/dt,3),seconds=dt,miss=stats[0],routes=stats[1],fills=stats[2],**extra)
        print(scale,place,direct,len(out),row['tps'],stats,digest[:7],flush=True)
        return row

    def sweep(self,save,weights=(16,1,.25,.0625,.015625,0)):
        rows=[]
        for scale,place,direct in [(0,False,True),(0,False,False)]+[(s,True,False) for s in weights]+[(0,False,False)]:
            rows.append(self.once(scale,place,direct))
            (self.here/'experiments/long'/(save+'.json')).write_text(json.dumps(rows,indent=2))
        return rows
