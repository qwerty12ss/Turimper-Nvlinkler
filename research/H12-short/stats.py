from pathlib import Path
import json,csv,statistics as st,math,sys
def save(p,rows):
    if not rows:return
    with p.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def summary(path,verbose=True):
    rows=[json.loads(line) for line in (path/'runs.jsonl').read_text().splitlines() if line]
    rows=[r for r in rows if r['rep']>=0]
    by={}
    for r in rows:by.setdefault(r['variant'],[]).append(r)
    if not by:return
    tags=['base']+[i for i in by if i!='base'] if 'base' in by else list(by)
    keys=set.intersection(*[{(i['case'],i['rep']) for i in by[tag]} for tag in tags])
    if not keys:return
    items=[x for x in rows if (x['case'],x['rep']) in keys]
    acc=[];table=[]
    for case in ['ALL']+sorted(set(i['case'] for i in items)):
        for t in tags:
            selected=[i for i in items if i['variant']==t and (case=='ALL' or i['case']==case)]
            s=lambda col:sum(i[col] for i in selected)
            d=dict(suite=path.name,case=case,variant=t,n=len(selected),tokens=s('generated')-len(selected),windows=s('windows'),accepted=s('accepted'),offered=s('drafted'),decode_s=s('decode_s'),window=1000*s('decode_s')/s('windows'),accept=100*s('accepted')/s('drafted'),tps=(s('generated')-len(selected))/s('decode_s'),ms_per_token=s('decode_s')*1000/(s('generated')-len(selected)),mean_pp=s('prefill_s')/len(selected),id_mismatch=sum(not i['ref_equal'] for i in selected),min_hits=min(i['cached'] for i in selected),max_hits=max(i['cached'] for i in selected))
            if t==tags[0]:b=d.copy()
            d.update(delta_pp=d['accept']-b['accept'],delta_window=d['window']-b['window'],speed_pct=100*(d['tps']/b['tps']-1))
            table.append(d)
            if case=='ALL' or verbose:
                print(case,t,d['n'],int(d['windows']),*(round(d[k],4) for k in ('window','accept','tps','delta_pp','delta_window','speed_pct')),d['id_mismatch'])
            if case=='ALL':acc.append(d)
    save(path/'summary.csv',table)
    return acc
if __name__=='__main__':
    root=Path(__file__).parent/'runs'
    if len(sys.argv)>1:summary(root/sys.argv[1])
    else:
        z=[]
        for d in sorted(root.glob('*/done')):z.extend(summary(d.parent,False) or [])
        save(root.parent/'overview.csv',z)
