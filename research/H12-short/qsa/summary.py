from pathlib import Path
import statistics as st,csv,json,sys,math
base=Path(__file__).parent
records=[]
for run in sys.argv[1:]:
    p=base/run
    pairs=[json.loads((p/f'gpu{g}.json').read_text()) for g in (0,1)]
    for case,data in pairs[0]['records'].items():
        two=[r['records'][case] for r in pairs]
        def times(v):
            return list(map(max,zip(*(t['t'][v]['runs_us'] for t in two))))
        a=times('-1')
        for v in data['t']:
            b=times(v)
            savings=[x-y for x,y in zip(a,b)]
            records.append(dict(run=run,case=case,variant=int(v),spec='H11K' if int(v)<0 else pairs[0]['opts'][int(v)],baseline=st.median(a),candidate=st.median(b),saving=round(st.median(savings),4),wins=sum(u>0 for u in savings),total=len(b),bitdiff=0))
with (base/'pairs.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
for case in ['pitch128','pitch256','pitch512','dense128','dense256','dense512']:
    first=[r for r in records if r['case']==case and r['run']==sys.argv[1]]
    print(case,first[0]['baseline'],[(r['variant'],r['spec'],r['saving'],r['wins']) for r in sorted(first,key=lambda x:-x['saving'])[:3]])
