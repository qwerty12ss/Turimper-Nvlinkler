"""Aggregate host placement for current pinned mappings. No page migration, no raw addresses exported."""
import os, re,json
from pathlib import Path
from bisect import bisect_right
def snapshot(p,b,rank,directory):
    fn=directory/f'numa-rank{rank}.json'
    if fn.exists():return
    regions={}
    for s in Path('/proc/self/numa_maps').read_text().splitlines():
        counts=dict((int(i),int(v)) for i,v in re.findall(r'\bN(\d+)=(\d+)\b',s))
        regions[int(s.split()[0],16)]=counts
    spans=[]
    for s in Path('/proc/self/maps').read_text().splitlines():
        lo,hi=[int(y,16) for y in s.split()[0].split('-')]
        spans.append((lo,hi))
    bases=[a for a,_ in spans]
    tensors={'FP8':[p.banks[l][k] for l in range(40) for k in ('w13_weight','w2_weight')],'scales':list(p.scales.values()),'LM_head':[b.pin]}
    out={}
    for label,ts in tensors.items():
        vmas={};num=0
        for t in ts:
            point=t.data_ptr();n=t.nbytes
            i=bisect_right(bases,point)-1
            if i>=0:
                lo,hi=spans[i]
                if lo<=point and point+n<=hi and regions.get(lo):
                    vmas[(lo,hi)]=regions[lo];num+=n
        page=os.sysconf('SC_PAGE_SIZE')
        counts=[sum(r.get(i,0) for r in vmas.values())*page for i in [0,1]]
        out[label]=dict(expected=sum(t.nbytes for t in ts),addresses_covered=num,vm_bytes=sum(hi-lo for lo,hi in vmas),mapped_node_bytes=counts,count=len(vmas))
    fn.write_text(json.dumps(out,indent=2))
