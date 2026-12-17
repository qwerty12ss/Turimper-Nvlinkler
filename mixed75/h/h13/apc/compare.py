"""Summarize private probe directories. No prompts, IDs or logits in output."""
import argparse, csv, json, os, sys
from pathlib import Path
import numpy as np
os.umask(0o077)

def first(a,b):
    return next((i for i,(l,r) in enumerate(zip(a,b)) if l!=r),min(len(a),len(b))) if a!=b else None

def logits(a,b):
    if not (a.is_file() and b.is_file()):return {}
    x,y=[np.load(p,allow_pickle=False) for p in (a,b)]
    if x.shape!=y.shape or x.size!=x.shape[-1]:
        raise ValueError(f'not one distribution {x.shape!r}, {y.shape!r}')
    same=x.dtype==y.dtype and x.tobytes()==y.tobytes()
    x,y=x.astype(np.float64).ravel(),y.astype(np.float64).ravel()
    mask=np.isfinite(x)
    result=dict(width=x.size,finite=int(mask.sum()),same_logits=same)
    if not np.array_equal(mask,np.isfinite(y)) or not mask.any() or not all(np.isneginf(t[~mask]).all() for t in (x,y)):
        return {**result,'support_error':True}
    x,y=x[mask],y[mask]
    def norm(a):
        s=a-a.max()
        return s-np.log(np.exp(s).sum())
    def gap(a):
        top=np.partition(a,-2)[-2:]
        return float(top[1]-top[0])
    l,r=norm(x),norm(y)
    return dict(result,first_kl_lr=max(0.,float(np.sum(np.exp(l)*(l-r)))),
                first_kl_rl=max(0.,float(np.sum(np.exp(r)*(r-l)))),
                max_abs=float(np.max(np.abs(x-y))),unequal=int(np.sum(x!=y)),
                same_top1=bool(np.argmax(x)==np.argmax(y)),left_margin=gap(x),right_margin=gap(y))

def traces(path):
    if not path.is_file():return {},0,0
    data={}; errors=missing=0
    for line in path.read_text().splitlines():
        x=json.loads(line)
        if 'error' in x:errors+=1
        if 'unavailable' in x:missing+=1
        if 'key' not in x:continue
        idx=(x['remaining'],x['layer'],x['key'])
        if idx in data: raise ValueError(f'duplicate diagnostic entry {path} {idx}')
        data[idx]=x
    return data,errors,missing

def changed_row(a,b):
    if 'rows' not in a or 'rows' not in b or a['start']!=b['start'] or a['shape']!=b['shape']:return None
    for i in range(0,len(a['rows']),16):
        if a['rows'][i:i+16]!=b['rows'][i:i+16]:return a['start']+i//16
    return None

def state(a,b):
    summary=[]; diff=[]
    for rank in [0,1]:
        x,e,m=traces(a/f'rank{rank}.jsonl')
        y,f,n=traces(b/f'rank{rank}.jsonl')
        if not x or not y:continue
        both=set(x)&set(y)
        name=(a.name,b.name,rank)
        for k,r in x.items():
            if k not in both:continue
            s=y[k]
            # Equal remaining lengths alone do not ensure equal chunk geometry.
            if (r['actual'],r['padded'],r['sp'])!=(s['actual'],s['padded'],s['sp']):continue
            if any(r[t]!=s[t] for t in ['sha','shape','dtype']):
                diff.append([*name,*k,changed_row(r,s),r['kind']])
        for tail in sorted(set(k[0] for k in both),reverse=True):
            keys=[k for k in both if k[0]==tail]
            sample=keys[0]
            if x[sample]['actual']!=y[sample]['actual'] or x[sample]['padded']!=y[sample]['padded']:
                continue  # compare valid rows by logical offsets with align.py
            diffs=[v for v in diff if v[:3]==list(name) and v[3]==tail]
            summary.append(dict(left=a.name,right=b.name,rank=rank,remaining=tail,common=len(keys),changed=len(diffs),
                                layers=len(set(k[1] for k in keys)),errors=e+f,missing=m+n,
                                only_one=sum(k[0]==tail for k in set(x)^set(y)),
                                first=diffs[0][4:7] if diffs else None,
                                first_ssm=next((v[4] for v in diffs if v[5]=='pre_gdn_ssm'),None),
                                first_conv=next((v[4] for v in diffs if v[5] in ('pre_ple_conv','pre_gdn_conv')),None),
                                first_activation=next((v[4:7] for v in diffs if not v[5].startswith(('pre_','post_'))),None)))
    return summary,diff

def compare(a,b):
    left,right=[json.loads((d/'generated.json').read_text()) for d in (a,b)]
    info=dict(left=a.name,right=b.name,left_n=len(left),right_n=len(right),first_diff_zero_based=first(left,right),
              **logits(a/'first.npy',b/'first.npy'))
    return info

def process(folder):
    run=json.loads((folder/'metrics.json').read_text())
    rows=[r for r in run['rows'] if r['images']==2]
    if len({r['prompt_sha'] for r in rows})>1:raise ValueError('different prompt IDs')
    if not all(r['cache_safe'] and r['usage_ok'] for r in rows):raise ValueError('unsafe cache or usage')
    summaries=[]; changes=[]; pairs=[]
    for i,r in enumerate(rows):
        for s in rows[i+1:]:
            a,b=folder/r['case'],folder/s['case']
            info=compare(a,b)
            info.update(same_answer=r['text_sha']==s['text_sha'],left_cached=r['cached'],right_cached=s['cached'])
            pairs.append(info)
            print(a.name,b.name,info['left_n'],info['right_n'],'diff',info['first_diff_zero_based'],
                  'KL',f"{info.get('first_kl_lr',float('nan')):.6g}",'same logits',info.get('same_logits'))
            st,df=state(a,b)
            summaries.extend(st); changes.extend(df)
            for x in st:
                print(' rank',x['rank'],'tail',x['remaining'],'changed',x['changed'],'/',x['common'],
                      'errors',x['errors'],'missing',x['missing'],'first',x['first'],'act',x['first_activation'])
    target=folder/'comparison.json'
    target.write_text(json.dumps(dict(complete=run['complete'],pairs=pairs,states=summaries),
                                 indent=2,allow_nan=False)+'\n')
    with (folder/'differences.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['left','right','rank','remaining','layer','key','first_different_row_in_chunk','kind'])
        w.writerows(changes)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',nargs='+',type=Path)
    args=parser.parse_args()
    for path in args.paths:process(path.resolve())
