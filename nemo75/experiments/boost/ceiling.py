"""Simulate the complete candidate trajectory. The DP oracle knows the future."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import sys
lab=Path(__file__).parent.resolve()
sys.path.insert(0,str(lab.parents[1]))
from decode.cost import MATCH,EDGES
def load_rows(name):
    x=json.loads((lab/name).read_text())
    return x['rows']
def time_model(tag):
    data=json.loads((lab/(tag+'.json')).read_text())
    costs=[r['mtp_window_ms'] for r in data if r.get('fixed')]
    assert len(costs)==5
    return costs
def ideal(rows,cost,cap=5):
    n=len(rows)
    dp=[0]*(n+6);at=[None]*n
    for i in reversed(range(n)):
        candidates=min(cap,rows[i][0])
        dp[i],at[i]=min((cost[max(0,k-1)]+dp[i+1+k],k+1) for k in range(candidates+1))
    pos=0;freq=Counter()
    while pos<n:
        freq[at[pos]]+=1
        pos+=at[pos]
    return dp[0],freq
def policy(rows,cost,cap=5,bias=0,next_bias=0,threshold=1,draft=.61):
    i=0;total=0;freq=Counter()
    rate=.13 if cost[0]<15 else .111
    while i<len(rows):
        matched,*gaps=rows[i]
        n=1;paid=1;prob=1.
        while True:
            j=n-1
            q=MATCH[j][bisect_right(EDGES,gaps[j])]
            prob*=max(.01,min(.999,q+bias))
            if j and prob<threshold*rate*(cost[j]-cost[j-1]-draft):
                n-=1
                break
            if n==cap: break
            chance=(.47,.46,.39,.33)[j]+.022*min(11.,gaps[j])+next_bias
            if prob*min(.99,chance)<=threshold*rate*(cost[n]-cost[n-1]):break
            n+=1;paid+=1
        i+=min(matched,n)+1
        total+=cost[n-1]+draft*(paid-n)
        freq[n]+=1
    return total,freq
def describe(rows,cost):
    total=len(rows)
    def rate(ms):return round(total*1000/ms,2)
    fixed=[]
    for d in range(1,6):
        pos=num=0
        while pos<total:
            pos+=min(d,rows[pos][0])+1
            num+=1
        fixed.append(rate(cost[d-1]*num))
    return dict(n=total,fixed=fixed,ideal=[rate(ideal(rows,cost,j)[0]) for j in range(1,6)],threshold=[rate(policy(rows,cost,threshold=j)[0]) for j in (.6,.8,1,1.2,1.4)],accuracy=[round(sum(x[0]>=j for x in rows)/total,3) for j in range(1,6)])
def describe_all():
    table={}
    for path in sorted(lab.glob('replay_*.json')):
        label='long' if '520192' in path.name else 'short'
        stem='next_fixed_'+label
        if not (lab/(stem+'.json')).exists():stem='fixed_'+label
        table[path.stem]=describe(load_rows(path.name),time_model(stem))
        print(path.stem,table[path.stem])
    (lab/'ceiling.json').write_text(json.dumps(table,indent=2))
if __name__=='__main__':describe_all()
