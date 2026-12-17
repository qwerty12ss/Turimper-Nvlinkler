from pathlib import Path
import json,csv,statistics as st,sys
D=Path(__file__).parent.resolve()
name=sys.argv[1] if len(sys.argv)>1 else 'r4-tree'
assert name.startswith('r') and name.replace('-','').isalnum()
with (D.parents[2]/'runs'/name/'runs.jsonl').open() as f:
    data=[json.loads(line) for line in f if line.endswith('\n')]
arms=sorted(set(r['variant'] for r in data))
sets={a:{(r['case'],r['rep']):r for r in data if r['variant']==a and r['rep']>=0} for a in arms}
common=sorted(set.intersection(*(set(v) for v in sets.values())))
print(name,len(common),[c for c,r in common])
base=sets['base']
res=[]
for a in arms:
    g=sets[a]
    def total(field):return sum(g[k][field] for k in common)
    sw=[int(base[k]['windows']-g[k]['windows']) for k in common]
    dt=[100*(g[k]['decode_tps']/base[k]['decode_tps']-1) for k in common]
    num=total('generated')-len(common)
    same=sum(g[k]['ids_sha256']!=base[k]['ids_sha256'] for k in common)
    ratio=100*total('accepted')/total('drafted')
    res.append(dict(arm=a,n=len(common),ids_diff=same,windows=int(total('windows')),accepted=int(total('accepted')),ratio=round(ratio,4),window=round(sum(g[k]['window_ms']*g[k]['windows'] for k in common)/total('windows'),5),tps=round(num/total('decode_s'),4),save=sum(sw),wins=sum(x>0 for x in sw),loss=sum(x<0 for x in sw),wo_best=sum(sw)-max(sw),wo_worst=sum(sw)-min(sw),med_speed=round(st.median(dt),3)))
with (D/(name+'-paired.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=res[0].keys());w.writeheader();w.writerows(res)
print(list(res[0]))
for row in sorted(res,key=lambda r:-r['tps']):
    print(*row.values())
