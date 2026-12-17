"""One response in each arm per block. No metrics from audits or profiles in timings."""
import csv,sys,json,random,itertools,statistics
from pathlib import Path
import numpy as np
from kl import compare
R=Path(__file__).resolve().parents[1]
phase={'A':'live2','C':'live1','E':'joint'}
def save(f,rows):
 with f.open('w') as stream:
    c=csv.DictWriter(stream,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
def read(q,key):
 return [json.loads(s) for s in (R/'results'/(key+q)/'results.jsonl').read_text().splitlines()]
def plan(k):
 rng=random.Random(625202+int(k))
 blocks=list(itertools.permutations(phase))*2
 rng.shuffle(blocks)
 return [phase[x] for z in blocks for x in z]
def evaluate(tag,k,part):
 q=tag+k
 if part=='order':
    print(','.join('18:'+v+':fox' for v in plan(k)))
    return
 base=read(q,'base');audit=read(q,'audit')
 assert [i['phase'] for i in audit]==['live2audit','live1audit','jointaudit','live2audit']
 assert len(base)==3 and base[0]['cached']==0 and base[1]['cached']>0
 rows=base+audit+read(q,'trace')
 archive={i['id_hash'] for i in csv.DictReader(open(R.parent/'H18-window/data'/f't{k}.csv')) if i['phase']=='live2'}
 if part=='audit':
    checks=[compare(audit[0]['tag'],i['tag']) for i in audit[1:]]
    save(R/'data'/('kl-'+q+'.csv'),checks)
    for i in checks:print('audit',i['variant'],i['positions'],i['same_bits'],i['max'],flush=True)
    assert all(i['n']==i['m']==i['common']==i['positions']==i['same_bits'] and not i['changed_logits'] and not i['bad_argmax'] and not i['max'] for i in checks)
 else:
    speed=read(q,'speed'); assert [i['phase'] for i in speed]==plan(k)
    rows+=speed+read(q,'candidate')+read(q,'enhanced')
    if (R/'results'/('metrics'+q)/'done').exists():rows+=read(q,'metrics')
 assert archive=={i['id_hash'] for i in rows},('archive mismatch',k)
 assert all(len({i[f] for i in rows})==1 for f in ('text_hash','generated','windows','accepted','drafted'))
 assert len({i['cached'] for i in rows[1:]})==1
 assert all(i['prompt']==int(k)*1024 and i['effort']=='high' and i['image_tokens']==1024 and i['stopped'] and i['answer_ok'] and i['usage_ok'] and i['verified138'] and i['draft_stage3'] and i['cache_safe'] and i['hit_expected']==i['hit_observed'] and i['isolation_ok'] is not False and not i['mismatch'] and not i['preemptions'] for i in rows)
 print('control and archive pass',k,len(rows),rows[0]['id_hash'][:12],flush=True)
 if part=='audit':return
 fields='tag phase prompt cached prefix_hits prefix_queries prefill_s prefill_uncached_tps ttft_s visible_s wall_s decode_s window_ms decode_tps generated windows accepted drafted accepted_pct preemptions id_hash text_hash'.split()
 save(R/'data'/('requests-'+q+'.csv'),[{f:i[f] for f in fields} for i in rows])
 out=[];comp=[]
 for s,values in [('cold',base[:1]),('warmup',base[1:])]+[(u,[i for i in speed if i['phase']==v]) for u,v in phase.items()]:
    def total(f):return sum(i[f] for i in values)
    def med(f):return statistics.median(i[f] for i in values)
    rec=dict(k=int(k),arm=s,n=len(values),windows=total('windows'),window_ms=1000*total('decode_s')/total('windows'),tps=(total('generated')-len(values))/total('decode_s'),**{f:med(f) for f in 'prefill_s ttft_s visible_s wall_s decode_s generated cached accepted drafted accepted_pct'.split()})
    out.append(rec)
    print(k,s,'ms, tps, ttft, wall',*[round(rec[v],5) for v in ('window_ms','tps','ttft_s','wall_s')],flush=True)
 save(R/'data'/('summary-'+q+'.csv'),out)
 triples=[{r['phase']:r for r in speed[i:i+3]} for i in range(0,len(speed),3)]
 rng=np.random.default_rng(20261216+int(k))
 for a,b in [('A','C'),('A','E'),('C','E')]:
    for m in ['window_ms','decode_tps','ttft_s','visible_s','wall_s']:
        av,bv=np.array([[z[phase[a]][m],z[phase[b]][m]] for z in triples]).T
        d=bv-av;ix=rng.integers(len(d),size=(30000,len(d)))
        pct=100*d.mean()/av.mean()
        lo,hi=np.percentile(100*d[ix].mean(1)/av[ix].mean(1),[2.5,97.5])
        comp.append(dict(k=int(k),ref=a,variant=b,metric=m,n=len(d),delta=d.mean(),delta_pct=pct,lo_pct=lo,hi_pct=hi,wins=int(((d>0) if m=='decode_tps' else (d<0)).sum())))
        if m=='window_ms':print('mean change %',a,b,round(pct,3),[round(lo,3),round(hi,3)],flush=True)
 save(R/'data'/('paired-'+q+'.csv'),comp)
if __name__=='__main__':evaluate(*sys.argv[1:4])
