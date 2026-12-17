from pathlib import Path
import numpy as np,sys,json,hashlib,csv,statistics
base=Path(__file__).parent.resolve()
read=lambda f:json.loads(f.read_text())
def save(f,data):
 if not data:return
 with open(base/f,'w') as stream:
    writer=csv.DictWriter(stream,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
metrics=list(csv.DictReader((base/'pcie_nvml.csv').open()))
pairs=[]
for f in sorted((base/'results').glob('apc[PT][BS]/*/verified.json')):
 v=read(f);m=read(f.parent/(v['task']+'.json'));route=v['mode']
 x=[i for i in metrics if i['tag']==f.parent.parent.name and i['phase']=='dec' and int(i['k'])==v['k']]
 assert m['image']==1024 and len(x)==2
 rr=dict(series={'P':'H9-D0','T':'P7'}[f.parent.parent.name[3]],k=v['k'],route=route,cached=v['cached'],match=v['match'],**{a:round(m[a],4) for a in ('window_ms','decode_tps','accepted_pct','windows')})
 for gpu in x:
    rr['rxGiB'+gpu['gpu']]=round(float(gpu['rx_KBs'])/2**20,4)
    rr['txGiB'+gpu['gpu']]=round(float(gpu['tx_KBs'])/2**20,4)
 pairs.append(rr)
save('routes.csv',sorted(pairs,key=lambda x:(x['k'],x['series'],x['route'])))
if (base/'qsa/pair.intervals1.json').exists():
 samples=list(csv.DictReader((base/'bus.csv').open()))
 data=[]
 for i in (0,1):
    for win in read(base/f'qsa/pair.intervals{i}.json'):
        start=win['start'];end=win['end']
        z=[r for r in samples if r.get('gpu')==str(3+i) and start+.12<float(r['epoch'])<end-.1]
        if len(z)<3:continue
        row=dict(rank=i,name=win['name'],operations=win['n'],s=round(end-start,4),samples=len(z))
        for k in ('rx_KBs','tx_KBs'):
            row[k.split('_')[0]+'GiB']=round(statistics.median(float(r[k]) for r in z)/2**20,4)
        data.append(row)
 save('traffic.csv',data)
