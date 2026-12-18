"""Profile real verification windows at the retained long prefix."""
from torch.profiler import profile as torchprofile, ProfilerActivity
from collections import Counter

def trace_live(replay,tag,limit=60):
    m=replay.m
    out=replay.start(0,False)
    with torchprofile(activities=[ProfilerActivity.CUDA]) as prof:
        extra=replay.s.decode(out,limit)
        sync()
    events=[(e.name,e.device_index,e.time_range.start,e.time_range.end) for e in prof.events() if e.device_type.name=='CUDA']
    (STATE/'prof'/(tag+'.json')).write_text(json.dumps(events))
    rows=[]
    for d in (0,1):
        times=Counter()
        count=Counter()
        for name,dev,start,end in events:
            if dev!=d:continue
            k=name.split('(')[0].split('void ')[-1]
            times[k]+=(end-start)/extra['windows']/1000
            count[k]+=1
        data=[(k,round(v,5),round(count[k]/extra['windows'],2)) for k,v in times.most_common()]
        rows.append(dict(device=d,**extra,kernels=data))
        print(d,extra,round(sum(times.values()),3),[(k,round(v,3)) for k,v,_ in data[:7]])
    (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(rows,indent=2))
    return rows

def compare_gaps(rp,tag,repeat=2):
    rows=[]
    for trial in range(repeat):
        for mode in ([4,2,1] if trial%2==0 else [1,2,4]):
            p=rp.s.spec
            p.draft.configure(mode)
            for threshold in (0.,1.5,2.5,4.,7.,1000.):
                p.threshold=threshold
                row=rp.once(place=False)
                row.update(try_gap=threshold,vocab_size=8192*mode,trial=trial)
                rows.append(row)
                (here/'experiments/long'/(tag+'.json')).write_text(json.dumps(rows,indent=2))
    p.threshold=2.5
    p.draft.configure(4)
