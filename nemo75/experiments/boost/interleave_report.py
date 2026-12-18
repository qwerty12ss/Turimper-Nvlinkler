import csv,statistics
from pathlib import Path
from collections import defaultdict
groups=defaultdict(list)
for r in csv.DictReader(Path(__file__).with_name('interleave.csv').open()):
    groups[int(r['width']),int(r['n']),int(r['mode'])].append(float(r['median_us']))
for w,n in sorted(set((w,n)for w,n,j in groups)):
    ref=statistics.median(groups[w,n,0])
    print(w,n,round(ref,2),[round(100*(statistics.median(groups[w,n,j])/ref-1),1) for j in range(1,7)])
