"""Secondary conditional randomization test on the 16 original blocks per length.
No random resampling. The two H19 capture orders stay in their original slots.
This is a sensitivity analysis of session A, not an independent experiment.
"""
from pathlib import Path
from statistics import mean, median
from itertools import product,combinations
from collections import Counter
import csv,math

root=Path(__file__).resolve().parents[1]
def assignments(orders,version):
    if version=='H19':
        assert Counter(orders)==Counter(['BSsb','bsSB','SBbs','sbBS']*4)
        strata=[[i for i,o in enumerate(orders) if o[0].isupper()==upper] for upper in (True,False)]
        localFirst={i for i,o in enumerate(orders) if o[0] in 'Bb'}
    else:
        assert Counter(orders)==Counter(['UV','VU']*8)
        strata=[list(range(len(orders)))]
        localFirst={i for i,o in enumerate(orders) if o[0]=='U'}
    choices=[list(combinations(s,len(s)//2)) for s in strata]
    idx=[sorted(set().union(*c)^localFirst) for c in product(*choices)]
    assert idx.count([])==1 and idx.count(list(range(16)))==1
    assert len(idx)==(4900 if version=='H19' else 12870)
    return idx

def row(k,v,blocks,m,flips):
    def effect(b):
        loc=[float(r[m]) for r in b if r['graph'] in 'BbU']
        split=[float(r[m]) for r in b if r['graph'] in 'SsV']
        assert len(loc)==len(split)
        return mean(loc)-mean(split)
    d=list(map(effect,blocks))
    obs=math.fsum(d)
    scale=1000 if m=='wall_s' else 1
    # Each allowed reassignment reverses the contrast for exactly its flipped blocks.
    epsilon=1e-10
    count=sum(abs(obs-2*math.fsum(d[i] for i in f))>=abs(obs)-epsilon for f in flips)
    assert 2<=count<=len(flips) and count%2==0
    return dict(k=k,version=v,metric=m,mean_delta_ms=mean(d)*scale,median_delta_ms=median(d)*scale,
                local_slower=sum(x>0 for x in d),local_faster=sum(x<0 for x in d),blocks=len(d),
                permutations=len(flips),extreme=count,p=count/len(flips))

def main():
    rows=[]
    for k in (64,128,256,512):
        with (root/'data'/f'shorta{k}.csv').open() as f:
            raw=list(csv.DictReader(f))
        for v,prefix,n in [('H19','speed',4),('H15','control',2)]:
            seq=[r for r in raw if r['tag'].startswith(prefix)]
            assert len(seq)==16*n
            blocks=[seq[i:i+n] for i in range(0,len(seq),n)]
            orders=[''.join(r['graph'] for r in b) for b in blocks]
            flips=assignments(orders,v)
            for m in ['window_ms','wall_s']:
                rows.append(row(k,v,blocks,m,flips))
    adj=0
    for i,r in enumerate(sorted(rows,key=lambda x:x['p'])):
        adj=min(1.,max(adj,r['p']*(len(rows)-i)))
        r['p_holm_16']=adj
    with (root/'summary/permutation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print('{k} {version} {metric} {local_slower}/16 mean {mean_delta_ms:+.4f} median {median_delta_ms:+.4f} p={p:.6f} adjusted={p_holm_16:.6f}'.format(**r))
if __name__=='__main__':main()
