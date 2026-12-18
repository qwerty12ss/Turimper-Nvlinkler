import csv,statistics
from pathlib import Path
from collections import defaultdict
samples=defaultdict(list)
for r in csv.DictReader(Path(__file__).with_name('dense.csv').open()):
    samples[int(r['width']),int(r['n']),int(r['mode'])].append(float(r['median_us']))
for W in range(2,7):
    results=[]
    for shape in sorted(set(k for w,k,j in samples if w==W)):
        modes={j:statistics.median(v) for (w,k,j),v in samples.items() if w==W and shape==k}
        best=min(modes,key=modes.get)
        results.append((divmod(shape,100000),best,round(modes[0],1),round(modes[best],1)))
    print(W,results)
