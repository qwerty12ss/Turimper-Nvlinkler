"""Reproduce the original paired percentiles from exported A records with NumPy.
Convert resampled indices to frequency weights, rather than indexing observations.
"""
from aggregate import A,load
import numpy as np
from statistics import mean
import random,math
def run():
    if not __debug__:raise RuntimeError('Run without -O')
    checks=0
    worst=0.
    short=load(A/'summary/short.csv')
    for k in (64,128,256,512):
        data=load(A/'data'/f'shorta{k}.csv')
        sample=np.random.default_rng(20261217+k).integers(16,size=(40000,16))
        weights=np.zeros((40000,16),dtype=float)
        np.add.at(weights,(np.arange(40000)[:,None],sample),1)
        assert np.all(weights.sum(axis=1)==16)
        for prefix,kind,seed,orders in [('speed','paired',19021,['BSsb','bsSB','SBbs','sbBS']*4),
                                        ('control','control',1601,['UV','VU']*8)]:
            seq=[r for r in data if r['tag'].startswith(prefix)]
            random.Random(seed+k).shuffle(orders)
            assert ''.join(r['graph'] for r in seq)==''.join(orders)
            n=len(orders[0])
            groups=[seq[i:i+n] for i in range(0,len(seq),n)]
            for r in load(A/'data'/f'{kind}a{k}.csv'):
                m=r['metric']
                def cases(arms):
                    return np.array([mean(float(x[m]) for x in g if x['graph'] in arms) for g in groups])
                x,y=map(cases,[r['ref'],r['candidate']])
                distribution=(weights@y/(weights@x)-1)*100
                p=np.percentile(distribution,[2.5,97.5])
                assert len(groups)==int(r['n'])==16
                assert int(r['wins'])==sum(y>x if m=='decode_tps' else y<x)
                for name,val in [('A',x.mean()),('B',y.mean()),('delta',y.mean()-x.mean()),('delta_pct',(y.mean()/x.mean()-1)*100),('lo',p[0]),('hi',p[1])]:
                    diff=abs(float(r[name])-val)
                    assert math.isfinite(diff) and diff<1e-8,(k,prefix,r,name,val)
                    worst=max(worst,diff)
                if r['ref'] in ('Ss','V'):
                    version='H19' if prefix=='speed' else 'H15'
                    [z]=[s for s in short if (s['session'],s['k'],s['version'],s['metric'])==('A',str(k),version,m)]
                    assert r['lo']==z['lo'] and r['hi']==z['hi'] and r['wins']==z['wins']
                checks+=1
    assert checks==192
    print('Reproduced',checks,'contrasts across 4 sizes, 40000 draws per size, maximum absolute deviation',worst)
if __name__=='__main__':run()
