"""Window duration = sum(decode_s) / sum(windows). Bootstrap unit is a pair of responses."""
import statistics as st,csv,json
import numpy as np
from pathlib import Path
w=Path(__file__).resolve().parents[1]
def read(n):
 return [json.loads(l) for l in (w/'results'/n/'results.jsonl').read_text().splitlines()]
def write(n,r):
 with (w/'data'/n).open('w') as f:
    c=csv.DictWriter(f,fieldnames=r[0]);c.writeheader();c.writerows(r)
def group(k,series,arm,rows):
 def total(x):return sum(r[x] for r in rows)
 def med(x):return st.median(r[x] for r in rows)
 t=rows[0];assert all(i['phase']==t['phase'] for i in rows)
 r=dict(k=k,series=series,arm=arm,n=len(rows),windows=total('windows'),window_ms=1000*total('decode_s')/total('windows'),tps=sum(r['generated']-1 for r in rows)/total('decode_s'),accepted=total('accepted'),drafted=total('drafted'),accept_pct=100*total('accepted')/total('drafted'),prefill_tps=total('uncached')/total('prefill_s'))
 assert all(np.isclose(i['window_ms'],1000*i['decode_s']/i['windows']) for i in rows)
 assert all(np.isclose(i['decode_tps'],(i['generated']-1)/i['decode_s']) for i in rows)
 for key in ('prompt','cached','prefix_hits','prefix_queries','mm_hits','mm_queries','uncached','generated','preemptions','reasoning','prefill_s','local_tokenize_s','headers_s','queue_s','server_render_s','server_ttft_s','ttft_s','visible_s','wall_s','decode_s','window_ms','decode_tps','cached_pct'):
    r['med_'+key]=med(key)
 out.append(r)
 print(k,series,arm,*[round(r[f],4) for f in ('window_ms','tps','med_prefill_s','med_ttft_s','med_visible_s','med_wall_s','accept_pct','med_cached')])
rng=np.random.default_rng(1919)
out=[];paired=[];qual=[]
for k in ('128','256','512'):
 q='a'+k
 if not (w/'data'/('kl-'+q+'.csv')).exists():continue
 a,b,t=[read(x+q) for x in ('base','ab','trace')]
 group(k,'cold','H18',a[:1])
 group(k,'warmup','H18',a[1:])
 for mode,arm in [('live2','H18'),('dense','D'),('live1','C')]:
    group(k,'screen',arm,[i for i in b if i['phase']==mode])
 allruns=a+b+t
 if k!='128':
    rr=read('repeat'+q)
    cp=read('candidate'+q)
    allruns+=rr+cp
    assert len(rr)==16
    pairs=[sorted(rr[j:j+2],key=lambda t:t['phase'],reverse=True) for j in range(0,len(rr),2)]
    group(k,'confirm','H18',[v[0] for v in pairs])
    group(k,'confirm','C',[v[1] for v in pairs])
    for key in ['window_ms','decode_tps','ttft_s','visible_s','wall_s']:
        av,bv=np.array([[a0[key],b0[key]] for a0,b0 in pairs]).T
        delta=bv-av
        bs=rng.choice(delta,(30000,8),replace=True).mean(1)
        lo,hi=np.percentile(bs,[2.5,97.5])
        p=dict(k=k,metric=key,n=len(delta),H18=av.mean(),C=bv.mean(),C_minus_H18=delta.mean(),pct=100*delta.mean()/av.mean(),lo=lo,hi=hi,median=st.median(delta),wins=int(((delta>0) if key=='decode_tps' else (delta<0)).sum()))
        if key=='window_ms':print('paired',*[round(x,4) for x in [p['pct'],lo,hi,p['wins']]])
        paired.append(p)
 old={r['id_hash'] for r in csv.DictReader(open(w.parent/'H18-window/data'/f't{k}.csv')) if r['phase']=='live2'}
 kl=list(csv.DictReader(open(w/'data'/f'kl-{q}.csv')))
 assert len(kl)==3 and all(i['positions']==i['same_bits']==i['common']==str(a[0]['generated']) and not int(i['changed_logits']) and not float(i['max']) for i in kl)
 assert all(x['stopped'] and x['answer_ok'] and x['usage_ok'] and x['cache_safe'] and x['isolation_ok'] is not False and x['hit_expected']==x['hit_observed'] and x['verified138'] and x['image_tokens']==1024 and x['prompt']==int(k)*1024 and x['effort']=='high' and x['preemptions']==0 and x['mismatch']==0 for x in allruns)
 assert all(len({x[f] for x in allruns})==1 for f in ('id_hash','text_hash','generated','accepted','drafted','windows'))
 assert old=={a[0]['id_hash']}
 qual.append(dict(k=k,runs=len(allruns),windows=sum(x['windows'] for x in allruns),hash_archive=True,token_hash=a[0]['id_hash'],text_hash=a[0]['text_hash'],comparisons=len(kl),positions_each=a[0]['generated'],vocab=248320,same_bits=sum(int(x['same_bits']) for x in kl),max_kld=max(float(x['max']) for x in kl)))
write('requests.csv',out)
write('quality.csv',qual)
if paired:write('paired-requests.csv',paired)
