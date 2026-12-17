import os,sys,json,kl,csv
from pathlib import Path
d=Path(os.environ['U']); name=sys.argv[1]
obs=list(map(json.loads,(d/'results'/name/'results.jsonl').read_text().splitlines()))
k=obs[0]['k']
assert all(r['image_tokens']==1024 and r['answer_ok'] for r in obs)
assert obs[0]['cached']==0 and all(r['cached']=={128:129024,256:260352,512:523008}[k] for r in obs[1:])
assert len(set((r['id_hash'],r['text_hash'],r['windows'],r['accepted']) for r in obs[1:]))==1
def save(f,rows):
    with (d/'data'/(name+f+'.csv')).open('w') as w:
        c=csv.DictWriter(w,fieldnames=rows[0],lineterminator='\n');c.writeheader();c.writerows(rows)
save('',[{f:r.get(f,'') for f in ('tag','phase','cached','image_tokens','generated','prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms','windows','id_hash')} for r in obs])
checks=[]
aud=[r['tag'] for r in obs if r['phase'].endswith('audit')]
for tag in aud[1:]:
    r=kl.compare(aud[0],tag);checks.append(r)
    print('KL',r,flush=True)
    save('-kl',checks)
    assert r['n']==r['m']==r['common']==r['positions']==r['same_bits'] and not r['bad_argmax'] and not r['max']
