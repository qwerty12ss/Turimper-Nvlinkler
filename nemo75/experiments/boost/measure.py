"""Run via worker.py. All results kept without text or reasoning."""
from collections import Counter, defaultdict
from torch.profiler import profile, ProfilerActivity
import batch.waves as waves
import batch.prefill as bp

def counts():
    reports=[]
    for d in (0,1):
        a=(C.c_ulonglong*49)()
        assert m.lib.get_overlap(d,a)==0
        reports.append([list(a)[7*j:7*j+7] for j in range(7)])
    assert reports[0]==reports[1]
    return reports[0]

def observe(text,depth,limit=384,mode="cost",fresh=False,prof=False):
    if fresh:s.prefix=None
    s.request_policy=mode
    s.request_depth=depth
    if hasattr(m.lib,"get_overlap"):counts()
    r=s.ask(text,limit=limit,reuse=True)
    del r["text"]
    if hasattr(m.lib,"get_overlap"):
        a=counts()
        r['overlap']=a
        unique=sum(sum(row) for row in a)
        count=sum(sum(j*x for j,x in enumerate(row)) for row in a)
        r['instrumented_requests']=count
        r['duplicate_pct']=round(100*(count-unique)/max(count,1),2)
    print(time.strftime('%T'),r["input_tokens"],depth,mode,r["output_tokens"],r["cached"],r["ttft_ms"],r["decode_tps"],r.get("duplicate_pct"),r["sha256"][:9],flush=True)
    return r

def trace(text,tag,limit=48,fresh=False):
    s.request_policy='margin'
    s.request_depth=5
    if fresh:s.prefix=None
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        r=s.ask(text,limit=limit,reuse=True)
        sync()
    events=[(e.name,e.device_index,e.time_range.start,e.time_range.end) for e in prof.events() if e.device_type.name=='CUDA']
    (out/(tag+'.json')).write_text(json.dumps(events))
    rows=[]
    for d in (0,1):
        times=Counter()
        spans=[]
        for name,dev,start,end in events:
            if dev!=d:continue
            k=name.split('(')[0].split('void ')[-1]
            times[k]+=(end-start)/1000
            spans.append((start,end))
        edge=0;busy=0
        for start,end in sorted(spans):
            busy+=max(0,end-max(edge,start))
            edge=max(edge,end)
        norm=max(1,r.get('windows',1))
        rows.append(dict(d=d,windows=norm,total_ms=(max(b for a,b in spans)-min(a for a,b in spans))/1000,busy_ms=busy/1000,kernels=[(k,round(v/norm,5)) for k,v in times.most_common(80)]))
        print("trace",tag,d,round(busy/1000,1),rows[-1]['kernels'][:5],flush=True)
    (lab/(tag+'.json')).write_text(json.dumps(rows,indent=2))

def measure(n,idx,tag,limit=384):
    text=prompt(n,idx)
    records=[]
    def record(d,mode="cost"):
        r=observe(text,d,limit,mode,fresh=not records)
        if records: assert records[0]['sha256']==r['sha256']
        records.append(r)
        (lab/(tag+'.json')).write_text(json.dumps(records,indent=2))
    record(0)
    for d in (1,2,3,4,5):record(d)
    record(5,"margin")
    return text
