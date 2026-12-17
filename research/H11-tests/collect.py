from pathlib import Path
import csv,os,json,statistics as st,sys,hashlib
from collections import defaultdict
dst=Path(__file__).parent
lab=Path(os.environ['lab'])
orig=Path(os.environ['lab10'])/'results'/'H10'
static=Path(os.environ['ls0'])/'results'/'STATIC'
models=lab/'results'
def data(f):return json.loads(f.read_text())
def csvout(n,rows):
    if not rows:return
    with open(dst/(n+'.csv'),'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
fields='context prompt image generated reasoning_tokens prefill_tps decode_tps window_ms accepted_pct accepted proposed windows prefill_s decode_s ttft_s wall_s'.split()
rows=[];cold=[];tele=[];audits=[];ints={};results={};mem=[]
cases=('128-jsonedit','256-scene','512-guide')
for case in cases:
    k,t=case.split('-')
    ref=orig/case/'cold1'
    h=data(ref/(t+'.json'))
    ids=(ref/(t+'.hashes')).read_bytes()
    for tag,base in [('H10',orig),('STATIC',static)]+[(s.name,s) for s in sorted(models.glob('*')) if s.name not in ['TRACE'] and not s.name.startswith(('failed','bad','debug'))]:
        r=base/case
        metrics=[]
        for p in sorted(r.glob('cold*')):
            if not (p/'verified.json').is_file():continue
            val=data(p/'verified.json');j=data(p/(t+'.json'))
            assert j['matched_ids'] and val['cached']==0 and j['image']==1024 and j['prompt']==int(k)*1024 and j['request_limit'] is None
            assert all(j[x]==h[x] for x in ('request_sha256','image_sha256','input_sha256','effort'))
            b=j['start_epoch']
            ints[f'{t}-{tag}_{case}_{p.name}']=(tag,case,p.name,b,b+j['ttft_s'],b+j['wall_s'])
            iid=(p/(t+'.hashes')).read_bytes()
            same=ids==iid
            row=dict(tag=tag,k=k,task=t,rep=p.name,finish=j['finish'],match_ids=same,match_answer=h['answer_sha256']==j['answer_sha256'],**{a:j[a] for a in fields})
            cold.append(row);metrics.append(row)
        if not metrics:continue
        row=dict(tag=tag,k=k,task=t,n=len(metrics),stop=all(m['finish']=='stop' for m in metrics),same=all(m['match_ids'] for m in metrics),**{x:st.median(m[x] for m in metrics) for x in fields})
        audit=r/'audit.json'
        row.update(positions='',mean_kl='',warm_hits='',same_logits='',audit_same_cold='')
        if audit.is_file():
            info=data(audit);av=data(r/'audit3'/'verified.json')
            digest=r/'logit.sha256rows'; correct=(digest.read_bytes()==(orig/case/'logit.sha256rows').read_bytes() and digest.stat().st_size==32*(h['generated']-1))
            samea=ids==(r/'audit3'/(t+'.hashes')).read_bytes()
            row.update(positions=info['positions'],mean_kl=0 if correct and samea else (info['mean_kl'] if not info.get('unresolved') and info.get('method')=='full+sha256' else 'NA'),warm_hits=av['cached'],same_logits=correct,audit_same_cold=info['audit_cold'])
            audits.append(dict(tag=tag,case=case,positions=info['positions'],logits=info['logits'],same_ids=samea,hashes_equal=correct,top1_errors=info['top1_errors'],warm=av['cached'],mean_kl=row['mean_kl']))
        results[tag,case]=row
        for other in ['H10','STATIC','A1','F0','F1']:
            base0=results.get((other,case))
            for name in ['prefill_tps','decode_tps','window_ms','accepted_pct']:
                row['delta_'+name+'_vs_'+other]=(row[name]-base0[name] if name=='accepted_pct' else 100*(row[name]/base0[name]-1)) if base0 else ''
        print(case,tag,*(round(row[n],4) for n in ('prefill_tps','decode_tps','window_ms','accepted_pct')),'ids',row['same'],'KL',row['mean_kl'])
        rows.append(row)
for v in [Path(os.environ['lab10']),Path(os.environ['ls0']),lab]:
    f=v/'bus.csv'
    if not f.exists():continue
    obs=defaultdict(list)
    for x in csv.DictReader(open(f)):
        if x['tag'] not in ints or not x['used_MiB']:continue
        a,case,rep,b,m,e=ints[x['tag']];z=float(x['epoch'])
        stage='pp' if b+1<z<m-.18 else ('dec' if m+.18<z<e-.15 else '')
        if stage:obs[a,case,rep,x['gpu'],stage].append(x)
    for (a,case,rep,g,stage),x in obs.items():
        tele.append(dict(tag=a,case=case,rep=rep,gpu=g,stage=stage,n=len(x),max_vram=max(float(i['used_MiB']) for i in x),peak_C=max(float(i['core_C']) for i in x),**{key:st.mean(float(i[key]) for i in x) for key in ['rx_KBs','tx_KBs','sm_MHz','mem_MHz','core_C','power_W']}))
for f in [Path(os.environ['es'])/'state',*sorted(lab.glob('A1.oom*-state')),*sorted(lab.glob('*-mem'))]:
    for rank in [0,1]:
        inv=f/f'inventory-graphs-{rank}.json'
        path=f/f'mem{rank}.jsonl'
        if not inv.exists() or not path.exists():continue
        hist=list(map(json.loads,path.read_text().splitlines()))
        if not hist:continue
        stamp=next(i for i in hist if i['phase']=='graphs')
        mem.append(dict(after_graph_alloc=stamp['allocated']/2**20,after_graph_reserved=stamp['reserved']/2**20,after_graph_free=stamp['free']/2**20,tag='STATIC' if f==Path(os.environ['es'])/'state' else f.name.removesuffix('-state').removesuffix('-mem'),gpu=3+rank,expert_scales_MiB=data(inv)['totals']['device.expert_scales']/2**20,peak_alloc_MiB=max(i['max_alloc'] for i in hist)/2**20,max_reserved_MiB=max(i['max_reserved'] for i in hist)/2**20,min_sample_free_MiB=min(i['free'] for i in hist)/2**20,retries_logged=hist[-1]['retries'],oom_logged=hist[-1]['oom'],oom_during_request=f.name.startswith('A1.oom'),finished=sum(i['phase']=='end' for i in hist)))
for n,r in [('e2e',rows),('cold',cold),('telemetry',tele),('audit',audits),('memory',mem)]:csvout(n,r)
