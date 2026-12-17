"""Aggregate independent clean, timing and audit runs from this directory only."""
from pathlib import Path
import math,csv,statistics as st,sys,collections as co,json
H=Path(__file__).parent
def read(n):
    return [json.loads(v) for v in (H/'results'/n/'results.jsonl').read_text().splitlines() if v]
def save(p,rows):
    if not rows:return
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');w.writeheader();w.writerows(rows)
def values(x):
    return {f:x[f] for f in ('k','mode','tag','case','phase','cached','uncached','generated','id_hash','text_hash','arm_L','verified138','reasoning','preemptions','windows','drafted','accepted','mismatch','reuse','verifies')}
def perf(x):
    return dict(ttft=x['ttft_s']*1000,wall=x['wall_s']*1000,visible=(x['visible_s'] or 0)*1000,server_pp=x['prefill_s']*1e3,
                pp=x['prefill_uncached_tps'],dec=x['decode_tps'],win=x['window_ms'],accept=x['accepted_pct'],outper=(x['generated']-1)/x['windows'])
def gpu(x):
    t=x['ms']
    diff=lambda a,b:t[b]-t[a]
    z=dict(prepare=diff('before_prepare','prepared'),compute_pp=diff('prepared','last_chunk'),scales=diff('last_chunk','hot_end'),
           handoff=diff('last_chunk','handoff'),to_logits=diff('last_chunk','logits'),to_id=diff('last_chunk','first_id'),
           to_draft=diff('last_chunk','proposed'),to_verified=diff('last_chunk','verified'),head=diff('seed','head'),
           unpack=diff('end','unpack'),entry_hc=diff('begin','hc_start_done'),free=x['freeMiB'])
    if x.get('keep'):
        z.update(pack=0.,seed=diff('hot_end','seed'))
    elif 'pack_start' in t:
        z.update(pack=diff('pack_start','pack'),seed=diff('hot_end','seed'))
    else:
        z.update(pack=diff('hot_end','pack'),seed=diff('pack','seed'))
    if 'r13_fill' in t:
        z.update(snapshot=diff('before_prepare','r13_snapshot'),restore=diff('r13_snapshot','r13_restore'),
          move=diff('r13_layer0','r13_compact'),fill=diff('r13_compact','r13_fill'),reserve=diff('r13_restore','r13_layer0'))
    return z
def row(r):
    a=values(r)|perf(r)
    if 'gpu0' in r:
        d0,d1=[r[f'gpu{g}'] for g in (0,1)]
        assert d0['name']==d1['name']==a['tag']
        assert d0.get('keep')==d1.get('keep') and d0.get('reuse')==d1.get('reuse')
        p,q=map(gpu,[d0,d1]);a.update({k:max(p[k],q[k]) if k!='free' else min(p[k],q[k]) for k in p})
        a.update(keep=d0.get('keep',False),fast_plan=d0.get('fast_plan',False))
    return a
def aggregate(rs):
    def med(k):
        a=[r[k] for r in rs if k in r and r[k] is not None]
        return round(st.median(a),4) if a else None
    d={k:med(k) for k in list(perfkeys)+list(gpukeys)}
    d['p95_ttft']=round(sorted(r['ttft'] for r in rs)[math.ceil(.95*len(rs))-1],3)
    d['mean_pp']=round(st.mean(r['pp'] for r in rs),3)
    d['mean_dec']=round(st.mean(r['dec'] for r in rs),3)
    d['min_headroom']=min((r['free'] for r in rs if 'free' in r),default='')
    d['weighted_accept']=round(100*sum(r['accepted'] for r in rs)/sum(r['drafted'] for r in rs),3)
    return d
perfkeys=['ttft','wall','visible','server_pp','pp','dec','win','accept','outper']
gpukeys=['prepare','compute_pp','handoff','to_logits','to_id','to_draft','to_verified','scales','pack','seed','head','unpack','entry_hc','snapshot','restore','reserve','move','fill']
if __name__=='__main__':
    folder=H/'tables'
    folder.mkdir(exist_ok=True)
    total=[];summ=[];paired=[];gpus=[]
    for path in sorted((H/'results').glob('*/results.jsonl')):
        name=path.parent.name
        src=read(name)
        rows=[row(r) for r in src]
        total+=rows
        for r in src:
            if 'gpu0' in r:
                for g in (0,1):
                    t=r[f'gpu{g}']
                    gpus.append(dict(tag=r['tag'],rank=g,mode=t['mode'],**gpu(t)))
        for phase in ['time','clean','cold']:
            selection=[x for x in rows if x['phase']==phase]
            if not selection:continue
            groups=co.defaultdict(list)
            for x in selection:groups[x['mode']].append(x)
            for v,rs in sorted(groups.items()):
                d=dict(series=name,k=rs[0]['k'],phase=phase,mode=v,n=len(rs),**aggregate(rs))
                summ.append(d)
                if name in sys.argv or len(sys.argv)==1:print(name,phase,v,len(rs),*[d[k] for k in ('ttft','wall','prepare','handoff','mean_pp','mean_dec','win','weighted_accept')])
                if v==0:continue
                for a in rs:
                    ref=[b for b in groups.get(0,[]) if (b['case'],b['cached'])==(a['case'],a['cached'])]
                    if not ref:continue
                    control=aggregate(ref)
                    paired.append(dict(tag=a['tag'],series=name,k=a['k'],mode=v,phase=phase,ids=all(a['id_hash']==b['id_hash'] for b in ref),
                        txt=all(a['text_hash']==b['text_hash'] for b in ref),ttft_saved=control['ttft']-a['ttft'],wall_saved=control['wall']-a['wall'],
                        dec_pct=(a['dec']/control['dec']-1)*100,window_delta=a['win']-control['win'],accept_delta=a['accept']-control['accept']))
    for k,out in [('requests',total),('summary',summ),('paired',paired),('gpu',gpus)]:save(folder/(k+'.csv'),out)
