"""Compute rank-max paired cost and robust cross-treatment bounds, no GPU use."""
from collections import defaultdict
from pathlib import Path
import math,csv,statistics as st
d=Path(__file__).parent
records=defaultdict(list)
with (d/'timings.csv').open() as f:
    for r in csv.DictReader(f):
        if r['rank'] in ('max','2'):
            records[r['phase'], int(r['variant'])].append(float(r['before'])-float(r['after']))
def tailprob(n,k):
    return sum(math.comb(n,i) for i in range(k,n+1))/2**n
def stats(v):
    a=records['equal',v]
    b=records['distinct',v]
    p=tailprob(len(a),sum(x>0 for x in a))
    gain=st.mean(a)
    loss=-st.mean(b)
    viable=0 if gain<=0 else gain/(gain+max(0.,loss))
    return dict(variant=v,wins=sum(x>0 for x in a),n=len(a),p_sign=round(p,7),p_bonferroni=round(min(1.,p*len(modes)),7),
        same_mean_us=round(gain,3),same_median_us=round(st.median(a),3),diff_mean_us=round(-loss,3),
        diff_median_us=round(st.median(b),3),break_even_by_mean=round(viable,4))
modes=sorted(v for phase,v in records if phase=='equal')
all_results=[stats(v) for v in modes]
if all_results:
    w=csv.DictWriter(__import__('sys').stdout,list(all_results[0]))
    w.writeheader();w.writerows(all_results)
