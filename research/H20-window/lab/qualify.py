from pathlib import Path
import sys,csv
r=Path(__file__).resolve().parents[1]
tag=sys.argv[1]
choices=[]
for arm,graph in [('C','s'),('E','V')]:
 if arm=='E' and (r/('fallback-'+tag)).exists():continue
 values=[]
 for k in ('128','256','512'):
    p=list(csv.DictReader(open(r/'data'/('paired-'+tag+k+'.csv'))))
    row=next(i for i in p if i['ref']=='A' and i['variant']==arm and i['metric']=='window_ms')
    values.append(float(row['delta_pct']))
 assert len(values)==3
 if max(values)<=-5:choices.append((sum(values),graph))
if choices:print(min(choices)[1])
