"""Recheck metadata, full byte deltas and frame sequence. Do not retain prompts."""
from pathlib import Path
import sys,os,collections,json,csv,re
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def cat(k):
    if k.startswith('output'):return 'target' if k=='output0' else 'aux'
    return re.sub(r'\d+$','',re.sub(r'^(start|end)\d+_',r'\1_',k))
def check(a,b):
    summary=[]
    for rank in (0,1):
        def get(f):
            data=read(f/f'states{rank}.jsonl')
            err=[r for r in data if 'error' in r]
            if err:print('ERROR',len(err),str(err[0])[:620])
            assert data[-1].get('done')
            assert not err
            vals={(r['chunk'],r['key']):r for r in data if 'key' in r}
            assert len(vals)==sum('key'in r for r in data)
            return vals
        x,y=get(a),get(b)
        assert x.keys()==y.keys()
        s=collections.defaultdict(lambda:[0,0,0,0,0])
        for (i,key),u in x.items():
            v=y[i,key]
            stat=s[cat(key)]
            assert (u['shape'],u['dtype'],u['size'])==(v['shape'],v['dtype'],v['size'])
            eq=u['sha']==v['sha']
            if not eq and stat[4]<2:print('different',rank,i,key,u['shape'],v['delta'])
            stat[0]+=1;stat[1]+=u['size'];stat[4]+=int(not eq)
            if v['direct']:
                assert v['delta'] is not None
                assert (v['delta']==0)==eq
                stat[2]+=u['size'];stat[3]+=v['delta']
        for k,r in s.items():summary.append([a.name,b.name,rank,k,*r])
        print('rank',rank,'entries',len(x),'bytes',sum(v[1] for v in s.values()),'direct',sum(v[2] for v in s.values()),'failed',sum(v[-1] for v in s.values()))
        print(' '.join(f'{k}={v[0]}' for k,v in s.items()))
    return summary
if __name__=='__main__':
    raw=Path(os.environ['Y'])/'raw';a,b=sys.argv[1:3]
    rows=[]
    for p,q in zip(sorted(raw.glob(a+'-0*')),sorted(raw.glob(b+'-0*')),strict=True):
        rows+=check(p,q)
    assert rows
    with open(f'data/{a}-vs-{b}.csv','w') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(['ref','new','rank','field','tensors','bytes','direct_bytes','byte_errors','hash_errors']);out.writerows(rows)
    assert all(not x[-1] for x in rows)
