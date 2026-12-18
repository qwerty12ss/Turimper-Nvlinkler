"""Duration of the union of GPU activity and exposed copy time, measured with CUPTI."""
import json
from collections import Counter


def union_us(ranges):
    t=total=0
    for start,end in sorted(ranges):
        total+=max(0,end-max(t,start))
        t=max(t,end)
    return total


def classify(events):
    result=[]
    left=min(e[2] for e in events)
    right=max(e[3] for e in events)
    for d in (0,1):
        times=Counter()
        copies=[]
        rest=[]
        for name,dev,start,stop,stream in events:
            if dev!=d:continue
            base=name.partition('(')[0].partition('<')[0].removeprefix('void ')
            times[base]+=(stop-start)/1000
            is_h2d='htod' in name.lower() or 'host to device' in name.lower()
            (copies if is_h2d else rest).append((start,stop))
        active=union_us(copies+rest)
        summary=dict(device=d,wall_ms=(right-left)/1000,active_ms=active/1000,
                     copy_ms=union_us(copies)/1000,copy_count=len(copies),
                     copy_alone_ms=(active-union_us(rest))/1000,
                     kernels=dict((name,round(value,3)) for name,value in times.most_common(24)))
        result.append(summary)
        print('exposed',d,*(round(summary[k],2) for k in ('wall_ms','active_ms','copy_ms','copy_alone_ms','copy_count')),flush=True)
    return result


def short_stages():
    data={}
    for n in (256,1024,1337,3840):
        name='now_'+str(n)
        m.place(m.prefetch_profile)
        trace_prompt(n,name)
        data[n]=classify(json.loads((STATE/'prof'/(name+'.json')).read_text()))
        (here/'experiments/profile/now.json').write_text(json.dumps(data,indent=2))
    cache.check(True)
    return data

traced_short=short_stages()
