from pathlib import Path
import sys,json,csv
import kl
D=Path(__file__).resolve().parent
def read(n):return [json.loads(x) for x in (D/'results'/n/'results.jsonl').read_text().splitlines()]
def save(n,rows):
    with (D/'data'/n).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
rows=[];checks=[]
for k in (128,256,512):
    f=f's{k}'
    if not (D/'results'/f/'done').exists():continue
    obs=read(f)
    prior=json.loads((D.parent/'H17-draft/results'/f'ab{k}'/'results.jsonl').read_text().splitlines()[0])
    assert len(obs)==8 and all(o['id_hash']==prior['id_hash'] and o['text_hash']==prior['text_hash'] and o['answer_ok'] and o['stopped'] and o['image_tokens']==1024 and o['cache_safe'] for o in obs)
    assert obs[0]['cached']==0 and all(o['cached']=={128:129024,256:260352,512:523008}[k] for o in obs[1:])
    assert obs[3]['source18']=='empty' and obs[4]['source18']==obs[7]['source18']=='session'
    assert all(o['updated18'] for o in (obs[3],obs[4],obs[7]))
    assert obs[2]['windows']==obs[3]['windows'] and obs[2]['accepted']==obs[3]['accepted']
    for o in obs[6:]:
        r=kl.compare(obs[5]['tag'],o['tag'])
        assert r['n']==r['m']==r['common']==r['positions']==r['same_bits'] and not r['bad_argmax'] and not r['max']
        print('KL',r['ref'],r['variant'],r['same_bits'],r['max'])
        checks.append(r)
    for o in obs:rows.append({f:o.get(f,'') for f in ('tag','phase','cached','image_tokens','generated','prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms','windows','source18','updated18','id_hash')})
save('short.csv',rows);save('short-kl.csv',checks)
