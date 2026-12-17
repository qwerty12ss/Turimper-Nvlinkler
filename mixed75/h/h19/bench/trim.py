"""Log only counts, never labels, token sequences or adapter parameters."""
import re
from aggregate import *
rows=[]
for file in ['series.log','more.log','fused/run.log','fused/confirm.log']:
    sample=None
    for line in (D/file).read_text().splitlines():
        if line.startswith('H19 trim '):
            sample=[int(x)for x in line.split()[2:]]
        elif line.startswith('fast'):sample=None
        elif sample and re.match(r'^\w+-\d{3} ',line):
            name=line.split()[0]
            rows.append(dict(tag=name,excluded=sample[0],windows=sample[1],partial=sample[2]))
            sample=None
def base(tag):
    return tag.startswith('rSP_1-') or tag.startswith('cSP_1-')
b=[r for r in rows if base(r['tag'])]
assert len(b)==47 and sum(x['excluded']for x in b)==139
save(D/'data/trim.csv',rows)
print('Journaled',len(rows))
