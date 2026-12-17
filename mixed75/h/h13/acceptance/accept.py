"""Acceptance on original lab inputs. Keep private prompts, outputs, keys and logit tapes out of the report."""
from pathlib import Path
import math,csv,statistics as st,sys,os,json
import tables as a
from kl import compare
A=a.H
H=A.parent/'H13-lab'
t=A/'tables'
def of(src,k):return [json.loads(l) for l in (H/f'results/{src}{k}/results.jsonl').read_text().splitlines()]
def one(rows,**kw):
    z=[x for x in rows if all(x[k]==v for k,v in kw.items())]
    assert len(z)==1,(len(z),kw)
    return z[0]
def check(ks,full):
    pairs=[];co=[];kl=[];timeline=[];summary=[];cold=[]
    for k in ks:
        s=a.read('p13v'+str(k))
        assert len(s)==19
        prior=of('final',k)
        timeseries=of('time',k) if k!=128 else of('ladder','')
        for r in s:
            assert r['prompt_ids_equal'] and r['usage_ok'] and r['verified138'] and r['stopped'] and not r['preemptions'] and r['arm_L'] and not r['mismatch']
            assert r['image_tokens']==1024 and r['arm']==(['B'] if k==128 else ['S'])*2
            if r['phase'] not in ['clean','cold'] and r['mode']:
                assert r['reuse']==2 and all(r['gpu'+str(g)]['fast_plan'] and not r['gpu'+str(g)].get('keep',False) for g in (0,1))
        v=one(s,phase='verify')
        assert v['verifies']==4 and v['reuse']==2
        for g in (0,1):assert v[f'gpu{g}']['verify']
        first=one(s,phase='cold')
        ref=one(prior,phase='cold')
        assert first['cached']==0 and first['id_hash']==ref['id_hash'] and first['text_hash']==ref['text_hash'] and first['prompt']==ref['prompt']
        cold.append(dict(k=k,prompt=first['prompt'],ids=first['generated'],reused=first['reuse'],pp=first['prefill_uncached_tps'],dec=first['decode_tps'],sec=first['prefill_s'],ttft=first['ttft_s'],id_match=True))
        candidate=one(s,phase='audit',mode=2)
        for label,control in [('paired',one(s,phase='audit',mode=0)),('R6',one(timeseries,phase='audit',mode=0))]:
            assert candidate['cached']==control['cached'] and candidate['prompt']==control['prompt']
            d=dict(k=k,base=label,**compare(control['tag'],candidate['tag']))
            print('KLD',k,label,d['positions'],d['same_bits'],d['mean'],d['max'],flush=True)
            assert d['same_bits']==d['positions']==d['common']==d['n']==d['m'] and not d['mean'] and not d['bad_argmax']
            kl.append(d)
        timed=[a.row(r) for r in s if r['phase']=='time']
        assert len(timed)==3
        timeline.append(dict(k=k,**a.aggregate(timed)))
        perf=[r for r in s if r['phase']=='clean']
        assert len(perf)==12
        for i in range(0,len(perf),2):
            pair=perf[i:i+2]
            x,y=sorted(pair,key=lambda v:v['mode'])
            assert x['mode']==0 and y['mode']==2 and y['reuse']==2
            old=one(prior,phase='clean',mode=0,case=x['case'])
            for col in ['case','cached','uncached','generated','id_hash','text_hash','windows','drafted','accepted','prompt']:
                assert x[col]==y[col]==old[col],(x['case'],k,col,x[col],y[col],old[col])
            assert x['cached']>0
            pairs.append(dict(k=k,job=x['case'],first=pair[0]['mode'],ref=x['tag'],candidate=y['tag'],generated=y['generated'],identical=True,
                    delta_ttft_ms=round((x['ttft_s']-y['ttft_s'])*1e3,4),delta_wall_ms=round((x['wall_s']-y['wall_s'])*1e3,4),
                    dec_pct=round(100*(y['decode_tps']/x['decode_tps']-1),5)))
        for m in (0,2):
            group=[r for r in perf if r['mode']==m]
            d=a.aggregate([a.row(r) for r in group])
            summary.append(dict(k=k,mode=m,n=len(group),**d))
            print('CLEAN',k,m,*[d[v] for v in ['ttft','wall','mean_pp','mean_dec','weighted_accept','win']])
            for r in group:
                co.append(dict(k=k,mode=m,job=r['case'],tag=r['tag'],**{v[:-2]+"_ms":round(1000*r[v],4) for v in ['ttft_s','ttft_minus_prefill_s','server_render_s','server_ttft_s','prefill_s','queue_s','first_sse_s','visible_s','headers_s','wall_s'] if r.get(v)!=None}))
    for n,z in [('cold',cold),('matched',pairs),('audit',kl),('host_ms',co),('timers',timeline),('performance',summary)]:a.save(t/(n+'.csv'),z)
    if full:
        for f in ('AB','BA','128','256','512','cancel'):assert (A/(f+'.ok')).is_file()
        assert (A/'done').exists()
        for order in ['AB','BA']:
            z=json.loads((H/f'apc/main{order}/verified.json').read_text())
            assert len(z)==10
        print('PASSED',len(pairs),sum(i['generated'] for i in pairs),sum(r['positions'] for r in kl if r['base']=='R6'))
if __name__=='__main__':check(list(map(int,sys.argv[1:])) or [128,256,512],not sys.argv[1:])
