"""Extra archived and cold-vs-reused prefix comparisons. Preserve differing bits."""
from pathlib import Path
import os,json,csv,sys
from stage_tp import prior,U
assert __debug__
sys.path.insert(0,str(U))
import kl
old=Path((prior/'trace-path').read_text().strip())
raw=Path((U/'root').read_text().strip())
def results(folder,name):
    return [json.loads(s) for s in (folder/'results'/name/'results.jsonl').read_text().splitlines()]
records=[]
def check(k,kind,a,b):
    if kind.startswith('archived'):assert a['cached']==b['cached']
    for key in ['case','effort','local_count','image_start','image_tokens','prompt','prompt_ids_equal']:
        assert a[key]==b[key],key
    assert a['prompt_ids_equal'] and a['id_hash']==b['id_hash'] and a['text_hash']==b['text_hash']
    source=old if kind.startswith('archived') else raw
    info=kl.compare(str(source/a['tag']),str(raw/b['tag']))
    info.update(ref=a['tag'],variant=b['tag'])
    print(k,kind,info['positions'],info['same_bits'],info['max'],flush=True)
    records.append(dict(k=k,comparison=kind,**info))
for k in (128,256,512):
    if '--partial' in sys.argv and not all((U/f'results/bits{k}p{m}/done').exists() for m in [0,3]):continue
    a,b=[results(U,f'bits{k}p{m}') for m in [0,3]]
    hist=results(prior,f'new{k}')
    assert hist[5]['phase']=='audit' and hist[6]['phase']=='live3audit'
    check(k,'H17_cold_warm',a[0],a[1])
    check(k,'PP_cold_warm',b[0],b[1])
    check(k,'archived_H15_warm',hist[5],b[1])
    check(k,'archived_H17_warm',hist[6],b[1])
if '--partial' not in sys.argv:
    with open('tp2_crosscheck.csv','w') as f:
        out=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');out.writeheader()
        out.writerows(records)
