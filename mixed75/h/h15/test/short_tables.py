"""Recompute the anonymized short-test evidence from a private laboratory run."""
from pathlib import Path
import sys,json,csv,statistics
root = Path(sys.argv[1])
out = Path(sys.argv[2])
def save(name,rows):
    with (out / (name+'.csv')).open('w') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def read(name):
    return [json.loads(x) for x in (root/'results'/name/'results.jsonl').read_text().splitlines()]

def pair(name,a,b):
    if b['mode']==10:a,b=b,a
    assert a['mode']==10 and b['mode'] in (15,17,18)
    assert a['phase']==b['phase']=='clean' and a['cached']==b['cached']>0
    assert a['id_hash']==b['id_hash'] and a['text_hash']==b['text_hash']
    d=dict(test=name,k=a['k'],H14=a['tag'],candidate=b['tag'],mode=b['mode'])
    for k in ('prefill_s','ttft_s','visible_s','wall_s','decode_s'):
        d[k[:-2]+'_saved_ms']=round((a[k]-b[k])*1000,5)
    return d

s=[];p=[];g=[];q=[];kl=[]
columns=('tag k phase mode prompt cached uncached prefix_hits prefix_queries mm_hits mm_queries '
         'image_tokens generated reasoning prefill_s prefill_uncached_tps server_render_s '
         'ttft_s visible_s wall_s decode_s decode_tps windows window_ms accepted drafted '
         'accepted_pct recorded_windows quick14 repair15 verifies mismatch preemptions '
         'answer_ok id_hash text_hash').split()
for k in (128,256,512):
    for base in ('base','a','shadow','b','f','links14test','links14f','ab','meter','links14cold','links14confirm','repeat','steady','factor'):
        path=base+str(k)
        if not (root/'results'/path/'results.jsonl').exists():continue
        rows=read(path)
        for row in rows:
            assert row['effort']=='high' and row['images']==1 and row['prompt_ids_equal']
            d={key:row.get(key) for key in columns}
            enc=row.get('encoder14',[])
            d.update(covered=int(enc[0][1]) if enc else '',encoder_ms=enc[0][2] if enc else '')
            s.append(d)
            for i,t in enumerate(row.get('tail15',[])):
                if int(t[0]):
                    q.append(dict(tag=row['tag'],observation=i,shadow=t[0],layers=t[1],
                                  mismatches=t[2],local_keys=t[3],width=t[4],order=t[5]))
            for rank in [0,1]:
                worker=row.get('gpu'+str(rank)) or {}
                ms=worker.get('ms',{})
                for a,b in zip(ms,list(ms)[1:]):
                    g.append(dict(tag=row['tag'],mode=row['mode'],rank=rank,start=a,end=b,
                                  interval_ms=round(ms[b]-ms[a],5),end_ms=ms[b]))
        if base in ('a','b','f'):
            clean=[r for r in rows if r['phase']=='clean' and r['cached']]
            assert len(clean)=={'a':8,'b':12,'f':4}[base]
            p.extend(pair(path,x,y) for x,y in zip(clean[::2],clean[1::2]))
    for suffix in [f'a{k}',f'b{k}-17',f'b{k}-18',f'f{k}']:
        kl.append(json.loads((root/(suffix+'-KL.json')).read_text()))
for name,rows in [('short',s),('pairs',p),('events',g),('shadow',q),('short_kl',kl)]:
    save(name,rows)
for t,m in dict.fromkeys((d['test'],d['mode']) for d in p):
    print(t,m,*[round(statistics.median(d[key+'_saved_ms'] for d in p if (d['test'],d['mode'])==(t,m)),2)
                for key in ('ttft','visible','wall')])
