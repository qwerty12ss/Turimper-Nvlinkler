from pathlib import Path
import math,statistics as st,csv,json,os
from collections import defaultdict
from stats import save
src=Path(__file__).parent.resolve()
obs=list(csv.DictReader((src/'aer.csv').open()))
def q(data,p):return sorted(data)[round((len(data)-1)*p)]
changes=defaultdict(list)
for a,b in zip(obs,obs[1:]):
    if a['job']!=b['job']:continue
    seconds=float(b['time'])-float(a['time'])
    if seconds<=0:continue
    changes[b['job']].append((int(b['84:00.0'])-int(a['84:00.0']))/seconds)
acc=[]
for f in sorted((src/'runs').glob('r[4-9]-*/done')):
    for line in (f.parent/'runs.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['rep']<0 or r['variant'].endswith('_meter'):continue
        label=r['name'][1]+'-mini-'+r['name']+'-'+str(r['idx'])
        z=changes.get(label,[])
        if len(z)<2:continue
        acc.append(dict(suite=r['name'],case=r['case'],arm=r['variant'],rate=st.mean(z),n=len(z),window=r['window_ms'],decode=r['decode_tps'],windows=int(r['windows']),prefill=r['prefill_s']))
if acc:
    by=defaultdict(list)
    for r in acc:by[r['suite'],r['case']].append(r)
    kept=[]
    for group in by.values():
        if len(group)<4:continue
        for key in ['rate','window','prefill']:
            med=st.median(r[key] for r in group)
            for x in group:x[key+'_delta']=x[key]-med
        kept.extend(group)
    save(src/'aer_by_case.csv',kept)
    def ranks(vec):
        v=sorted(vec)
        import bisect
        return [(bisect.bisect_left(v,i)+bisect.bisect_right(v,i))/2 for i in vec]
    def corr(key):
        x=ranks([r['rate_delta'] for r in kept]);y=ranks([r[key+'_delta'] for r in kept])
        return st.correlation(x,y) if len(set(x))>1 and len(set(y))>1 else None
    if kept:
        print('same family × task n',len(kept),'rho vs window / pp',corr('window'),corr('prefill'))
        print('quartiles of RxErr/s vs median window Δ',[(round(st.median(x['rate_delta'] for x in z),2),round(st.median(x['window_delta'] for x in z),4)) for i in range(4) if (z:=sorted(kept,key=lambda x:x['rate_delta'])[i*len(kept)//4:(i+1)*len(kept)//4])])
a,b=obs[0],obs[-1]
dif=lambda k:int(b[k])-int(a[k])
print('seconds',round(float(b['time'])-float(a['time']),2),'RxErr 3/4',dif('83:00.0'),dif('84:00.0'),'Fatal / nonfatal',dif('fatal'),dif('uncorrected'),'system logs MiB',round((dif('syslog')+dif('kern.log'))/2**20,2))
d=defaultdict(list)
for x in csv.DictReader(open(Path(os.environ['lab'])/'bus.csv')):
    if not x.get('used_MiB') or not x['tag'].startswith('mini-r') or x['tag'][6:7] not in '13456789':continue
    d[x['tag'][5:7],int(x['gpu'])].append(x)
result=[]
for (phase,g),xs in sorted(d.items()):
    m=dict(phase=phase,gpu=g,samples=len(xs))
    for k in ['core_C','power_W','sm_MHz','gen','lanes','used_MiB']:
        x=[float(r[k]) for r in xs if r[k]]
        if not x:continue
        for p in (0,.5,1):m[k+'_'+str(p)]=q(x,p)
    result.append(m)
save(src/'bus_summary.csv',result)
