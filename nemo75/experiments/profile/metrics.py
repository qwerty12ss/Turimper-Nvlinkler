"""Aggregate a bounded two-device tu10x trace. Flag gaps rather than resampling."""
from pathlib import Path
import sqlite3,sys,json
root=Path.home()/'.local/state/nemo75/prof'
db=sqlite3.connect(root/(sys.argv[1]+'.sqlite'))
result={}
for gpu in (3,4):
    tid=db.execute('select min(typeId) from GPU_METRICS where (typeId&255)=?',(gpu,)).fetchone()[0]
    rows=list(db.execute('select distinct timestamp from GPU_METRICS where typeId=? order by timestamp',(tid,)))
    info = result[gpu] = dict(samples=len(rows),duration=(rows[-1][0]-rows[0][0])/1e9,max_gap_ms=max(b[0]-a[0] for a,b in zip(rows,rows[1:]))/1e6)
    for n,v in db.execute('select m.metricName,avg(v.value) from GPU_METRICS v join TARGET_INFO_GPU_METRICS m using(typeId,metricId) where v.typeId=? and metricId in (2,7,8,9,16,18,22,23,25,27,29,31,32,33) group by m.metricName',(tid,)):
        info[n]=round(v,3)
print(json.dumps(result,indent=2))
