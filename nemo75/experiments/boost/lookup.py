"""Use an exact suffix of committed IDs to propose up to five tokens."""
import decode.cost
stock=decode.cost.CostPolicy
class MemoryPolicy(stock):
    setting=0
    def __init__(self,pos,cap):
        super().__init__(pos,cap)
        self.starts={}
        self.cursor=0
        self.lookups=[]
        self.lengths=[]
    def find(self,out,p,remaining):
        threshold=4
        size=len(out)
        cap=min(self.cap,remaining-1)
        if cap<2 or size<threshold+2:return
        while self.cursor+threshold+2<=size:
            j=self.cursor
            self.starts[tuple(out[j:j+threshold])]=j
            self.cursor+=1
        pos=self.starts.get(tuple(out[-threshold:]))
        if pos is None:return
        matched=threshold
        while matched<min(32,pos+threshold) and out[-matched-1]==out[pos+threshold-matched-1]:
            matched+=1
        start=pos+threshold
        if self.setting==1 and matched<6:return
        guess=p.v.tokens[1].item()
        agree=out[start]==guess
        if not agree and (matched<12 or p.result[0].item()>1.5):return
        if self.setting==2 and matched<8:
            if not agree or p.result[0].item()<1.:return
        if self.setting==1:
            cap=min(cap,3 if matched<10 else 5)
        elif self.setting==2:
            cap=min(cap,2 if matched<6 else 3 if matched<9 else 4 if matched<14 else 5)
        elif self.setting==3:
            cap=min(cap,3 if matched<6 else 5)
        chain=out[start:start+cap]
        p.v.tokens[1:1+len(chain)].copy_(torch.tensor(chain,dtype=torch.int32))
        torch.cuda.current_stream(0).synchronize()
        self.lengths.append((matched,agree))
        return len(chain)
    def choose(self,p,remaining):
        n=self.find(self.out,p,remaining)
        self.use=bool(n)
        if not n:return super().choose(p,remaining)
        self.produced=1
        self.prob=[]
        return n,n-1
    def observe(self,depth,row,draft,verify,commit):
        if not self.use:return super().observe(depth,row,draft,verify,commit)
        self.lookups.append([*self.lengths[-1],depth,row])
        self.windows+=1
def replay_memory(text,tag,limit,settings=(0,1,2,3,0)):
    scope={}
    src=(root/'decode/runtime.py').read_text()
    src=src.replace('scheduler = CostPolicy(m.pos, max_depth)','scheduler = CostPolicy(m.pos, max_depth)\n            scheduler.out=out')
    src=src.replace('mtp_depth=max_depth,','mtp_depth=max_depth,\n            lookup=getattr(scheduler,"lookups",[]),')
    exec(src,scope)
    prev=s.spec.decode
    try:
        s.spec.decode=scope['Speculation'].decode.__get__(s.spec)
        data=[]
        ctrl=observe(text,0,limit)
        for setting in settings:
            MemoryPolicy.setting=setting
            decode.cost.CostPolicy=MemoryPolicy if setting else stock
            r=observe(text,5,limit)
            assert ctrl['sha256']==r['sha256']
            data.append(dict(setting=setting,**r))
            (lab/(tag+'.json')).write_text(json.dumps(dict(greedy=ctrl,rows=data),indent=2))
            print('match',setting,len(r['lookup']),sum(a[3] for a in r['lookup']),sum(a[2] for a in r['lookup']))
    finally:
        s.spec.decode=prev
        decode.cost.CostPolicy=stock
