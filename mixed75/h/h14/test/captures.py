"""Export counts only from one private startup log."""
from collections import Counter
import csv
from pathlib import Path
import re
import sys
pattern=re.compile(r'H14 capture ([ABSbsUV]) W13 (\d+) PLE (\d+)')
seen=Counter()
with Path(sys.argv[1]).open(errors='replace') as f:
    for line in f:
        for key,w,p in pattern.findall(line):
            assert int(w)==38 and int(p)==(key in ('U','V'))
            seen[key,int(w),int(p)]+=1
assert seen==Counter({(k,38,int(k in 'UV')):2 for k in 'ABSbsUV'}),seen
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow(['graph','w13_per_capture','ple_per_capture','captures'])
for rec,n in sorted(seen.items()):
    writer.writerow([*rec,n])
