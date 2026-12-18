"""Summarize overlap of H2D, kernels and peer transfers from a single prompt."""
from collections import Counter
import json,sys
from pathlib import Path
root=Path.home()/'.local/state/nemo75/prof'

def summarize(tag):
    events=json.loads((root/(tag+'.json')).read_text())
    first=min(s for name,d,s,e,stream in events)
    total=max(e for name,d,s,e,stream in events)-first
    result=[]
    print(tag,"ms",round(total/1000,3))
    for gpu in [0,1]:
        changes=[]
        times=Counter()
        h2d=[]
        for name,d,s,e,stream in events:
            if d!=gpu:continue
            base=name.split("(")[0].split("<")[0].removeprefix('void ')
            if 'HtoD' in name or 'Pageable -> Device' in name or 'Pinned -> Device' in name:
                category='host'
                if e-s>50:h2d.append(e-s)
            elif 'Memcpy' in name:category='copy'
            else:category='compute'
            changes.extend([(s,category,1),(e,category,-1)])
            times[base]+=(e-s)/1000
        prev=first
        dur=Counter()
        mode=Counter()
        for x,key,n in sorted(changes)+[(total+first,'compute',0)]:
            if x>prev:
                label='+'.join(sorted(k for k in mode if mode[k])) or 'idle'
                dur[label]+=(x-prev)/1000
            mode[key]+=n
            prev=x
        spans={k:round(v,3) for k,v in dur.most_common()}
        sums={k:round(v,3) for k,v in times.most_common(24)}
        us=round(sum(h2d)/max(1,len(h2d)),2)
        print(gpu,spans,"large",len(h2d),us,[(k[:70],v) for k,v in list(sums.items())[:9]])
        result.append(dict(gpu=gpu,ms=total/1000,overlap=spans,summed=sums,large=len(h2d),mean_us=us))
    Path(__file__).with_name(tag+'.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    for tag in sys.argv[1:]:summarize(tag)
