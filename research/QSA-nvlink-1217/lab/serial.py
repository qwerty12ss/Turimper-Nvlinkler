"""Sensitivity to adjacent timings: circular block bootstrap with 4 consecutive groups.
Enumerate all 16**4 ordered block draws to eliminate Monte Carlo error.
"""
from aggregate import A,load,save,avg
from itertools import product
import math
def quantile(values,p):
    z=(len(values)-1)*p
    i=int(z)
    return values[i]+(z-i)*(values[i+1]-values[i])
def main():
    rows=[]
    for k in (64,128,256,512):
        data=load(A/'data'/f'shorta{k}.csv')
        for label,prefix,a,b in [('H19','speed','Ss','Bb'),('H15','control','V','U')]:
            clean=[r for r in data if r['tag'].startswith(prefix)]
            n=len(a)+len(b)
            groups=[clean[j:j+n] for j in range(0,len(clean),n)]
            assert len(groups)==16 and all(sorted(a+b)==sorted(r['graph'] for r in g) for g in groups)
            for m in ['window_ms','wall_s']:
                def blocks(chars):
                    x=[avg([r for r in g if r['graph'] in chars],m) for g in groups]
                    return [sum((x+x)[i:i+4]) for i in range(16)]
                x,y=blocks(a),blocks(b)
                stats=sorted(100*((y[i]+y[j]+y[u]+y[v])/(x[i]+x[j]+x[u]+x[v])-1) for i,j,u,v in product(range(16),repeat=4))
                assert len(stats)==65536
                [ref]=[r for r in load(A/'summary/short.csv') if (r['session'],r['k'],r['metric'],r['version'])==('A',str(k),m,label)]
                assert math.isclose(100*(sum(y)/sum(x)-1),float(ref['pct']),abs_tol=1e-10)
                lo,hi=quantile(stats,.025),quantile(stats,.975)
                rows.append(dict(k=k,version=label,metric=m,groups_per_block=4,combinations=len(stats),mean_pct=ref['pct'],primary_lo=ref['lo'],primary_hi=ref['hi'],serial_lo=lo,serial_hi=hi))
                print(k,label,m,round(lo,3),round(hi,3))
    save('serial',rows)
if __name__=='__main__':main()
