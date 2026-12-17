"""Balanced AB/BA reuse of a single cached image and text at each length."""
from statistics import median
import csv,sys,json
from pathlib import Path
from tp2_ablation import ORDER
assert __debug__
names=['tag','cached','image_tokens','local_count','generated','prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms','windows','accepted','prefix_hits','prefix_queries','mm_hits','mm_queries','answer_ok','stopped','cache_safe']
if '--emit' in sys.argv or '--partial' in sys.argv:
    from stage_tp import U
    rows=[]
    for k in (128,256,512):
        folder=U/'results'/f'warm{k}'
        if '--partial' in sys.argv and not (folder/'done').exists():continue
        obs=list(map(json.loads,(folder/'results.jsonl').read_text().splitlines()))
        ref=json.loads((U/'results'/f'clean{k}p0'/'results.jsonl').read_text().splitlines()[1])
        assert len(obs)==len(ORDER)==12
        for r,m in zip(obs,ORDER):
            for key in ['cached','image_tokens','generated','local_count','windows','accepted','id_hash','text_hash','answer_ok','stopped','cache_safe']:
                assert r[key]==ref[key],(k,key)
            rows.append(dict(k=k,mode=m,same_ids=True,same_text=True,**{n:r[n] for n in names}))
    if '--emit' in sys.argv:
        with open('tp2_warm.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader()
            w.writerows(rows)
else:
    rows=list(csv.DictReader((Path(__file__).parent/'tp2_warm.csv').open()))
for k in (128,256,512):
    g=[r for r in rows if int(r['k'])==k]
    if '--partial' in sys.argv and not g:continue
    assert ''.join(str(r['mode']) for r in g)==ORDER
    assert all(int(r['cached'])>0 and all(str(r[c])=='True' for c in ('same_ids','same_text','answer_ok','stopped','cache_safe')) for r in g)
    groups=[[r for r in g if r['mode']==m] for m in '03']
    print(k,'H17, B8+C4, median paired difference')
    for key in ['prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms']:
        x,y=[[float(r[key]) for r in a] for a in groups]
        print(key,*(round(v,5) for v in (median(x),median(y),median(b-a for a,b in zip(x,y)))))
