"""Summarize synthetic latency without treating it as application throughput."""
from pathlib import Path
import json
import argparse
ap=argparse.ArgumentParser()
ap.add_argument('--dir',type=Path,default=Path(__file__).resolve().parent)
a=ap.parse_args()
def load(n):
    p=a.dir/n
    if not p.exists():return None
    d=json.loads(p.read_text())
    assert sorted(d)==['0','1'],f'need both ranks in {p}'
    assert len(d['0'])==len(d['1'])
    assert all(r['diff']==0 for rows in d.values() for r in rows)
    return list(zip(d['0'],d['1']))
def med(r,tag):return r['timings'][tag]['p50_us']
def upper(rs,tag):return max(med(r,tag) for r in rs)
def line(prefix,rs,ref,alts):
    vals=[f'{tag} {upper(rs,tag):.2f} ({100*(upper(rs,tag)/upper(rs,ref)-1):+.2f}%)' for tag in alts]
    print(f'{prefix} {ref} {upper(rs,ref):.2f}',*vals)
d=load('pre.json')
if d:
    print('Prefill (us/portion), max of GPU medians. Negative changes are faster.')
    for rs in d:
        line(rs[0]['width'],rs,'h9',['onepass','stream'])
        for k in ['onepass','stream']:
            retries=[100*r['diagnostics'][k]['replayed_rows']/r['rows'] for r in rs]
            print('  ',k,'replayed %',*[round(x,2) for x in retries])
    for n in (128,256,512):
        # Rough sensitivity using a *full* portion as proxy for one 64 MiB block
        # of score traffic. Exclude short final chunks as in H9.
        scores={tag:0. for tag in ('h9','onepass','stream')}
        for start in range(0,n*1024-4608+1,4608):
            w=(start+4608)//4
            if w<16384:continue
            for tag in scores:
                x=[(rs[0]['width'],upper(rs,tag)) for rs in d]
                l,lt=max(pair for pair in x if pair[0]<=w)
                h,ht=min(pair for pair in x if pair[0]>=w)
                delay=lt if l==h else lt+(ht-lt)*(w-l)/(h-l)
                scores[tag]+=delay*2304*w/16777216*10/1e6
        print(n,'K rough seconds saved on scored subset (synthetic linear interpolation only)',
              {tag:round(scores['h9']-scores[tag],4) for tag in ('onepass','stream')})
d=load('merge.json')
if d:
    print('Merge only (us/call)')
    for rs in d:line(rs[0]['kind'],rs,'h9',['hist','cub'])
d=load('pair.json')
if d:
    print('Pair graphs (us/call). B/S excludes tree-overlay. Join includes exchange.')
    for rs in d:
        for ref,prefix in [('B','S_'),('join_h9','join_')]:
            line(rs[0]['context_k'],rs,ref,[k for k in rs[0]['timings'] if k.startswith(prefix) and k!=ref])

