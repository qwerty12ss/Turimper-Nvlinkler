"""Paired medians in microseconds on the same shape. Exclude CPU startup."""
from statistics import median
import json
from pathlib import Path
import sys
a=json.loads(Path(__file__).with_name((sys.argv[1] if len(sys.argv)>1 else 'panel')+'.json').read_text())
for w,n,k in sorted({(x['width'],x['n'],x['k']) for x in a}):
    group=[r for r in a if (r['width'],r['n'],r['k'])==(w,n,k)]
    times=[median(t for x in group if x['mode']==mode for t in x['us']) for mode in range(12)]
    best=times.index(min(times))
    bw=n*k*2/times[best]/1000
    print(w,n,k,'best',best,'us',round(times[0],2),round(times[best],2),round((1-times[best]/times[0])*100,1),'%',round(bw,1),'GB/s')
