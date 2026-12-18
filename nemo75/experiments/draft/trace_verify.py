from torch.profiler import profile as torchprofile, ProfilerActivity
from collections import Counter
import re
def trace_verify(pr,depth=2,n=10,sample=0,tag='verify'):
    v=pr.v
    m=v.m
    prompt,actual,*_=samples[sample]
    cache.before_prefill()
    m.reset()
    m.clear_hist()
    h=bp.prefill(m,prompt[:-1],return_hidden=True)
    pr.seed(prompt[1:],h)
    tok=m.step(prompt[-1])
    cache.init_scores(mixprior)
    pr.boot()
    row=0
    def step():
        nonlocal row,tok
        pr.suggest(tok,row,depth)
        m.lib.verify_at(depth+1,m.pos)
        v.pending=depth+1
        pred=v.logits[:depth+1].argmax(-1).tolist()
        guesses=v.tokens[1:depth+1].tolist()
        row=0
        while row<depth and guesses[row]==pred[row]:row+=1
        v.commit(row+1)
        tok=pred[row]
    for _ in range(24):step()
    sync()
    with torchprofile(activities=[ProfilerActivity.CUDA]) as prof:
        for i in range(n):step()
        sync()
    events = [(e.name,e.device_index,e.time_range.start,e.time_range.end) for e in prof.events() if e.device_type.name=='CUDA']
    (STATE/'prof'/(tag+'.json')).write_text(json.dumps(events))
    from collections import defaultdict
    for d in (0,1):
        times=Counter()
        count=Counter()
        for name,dev,start,end in events:
            if dev!=d:continue
            k=name.split('(')[0].split('void ')[-1]
            times[k]+=(end-start)/n/1000
            count[k]+=1
        print(d,round(sum(times.values()),3),[(k,round(v,3),count[k]//n) for k,v in times.most_common(14)])
