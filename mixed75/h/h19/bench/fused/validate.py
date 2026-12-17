from pathlib import Path
import os,json,csv,sys
D=Path(os.environ['F'])
sys.path.insert(0,str(D))
import kl
def save(n,rows):
    with (D/'data'/n).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
rows=[];checks=[]
for k in (128,256,512):
    path=D/'results'/f'fast{k}'
    if not (path/'done').exists():continue
    obs=[json.loads(line) for line in (path/'results.jsonl').read_text().splitlines()]
    old=[json.loads(line) for line in (D/'results'/f's{k}'/'results.jsonl').read_text().splitlines()]
    assert len(obs)==21
    assert all(o['id_hash']==old[0]['id_hash'] and o['text_hash']==old[0]['text_hash'] and o['answer_ok'] and o['stopped'] and o['image_tokens']==1024 and o['cache_safe'] for o in obs)
    assert obs[0]['cached']==0 and all(o['cached']=={128:129024,256:260352,512:523008}[k] for o in obs[1:])
    for o in obs:
        rows.append({f:o.get(f,'') for f in ('tag','phase','mask19','cached','image_tokens','generated','prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms','windows','source18','updated18','id_hash')})
        if o['phase']=='audit':ref=o['tag']
        elif o['phase'].endswith('audit'):
            r=kl.compare(ref,o['tag'])
            print('KL',r['ref'],r['variant'],r['same_bits'],r['max'],flush=True)
            assert r['n']==r['m']==r['common']==r['positions']==r['same_bits'] and not r['bad_argmax'] and not r['max']
            checks.append(r)
    save('fused-short.csv',rows);save('fused-short-kl.csv',checks)
