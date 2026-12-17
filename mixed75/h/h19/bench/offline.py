from pathlib import Path
import math,csv,statistics
root=Path(__file__).parent/'data'
def read(file):
    with (root/file).open() as f:return list(csv.DictReader(f))
def write(file,rows):
    with (root/file).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
rows=[]
for i in [1,2]:
    g=read(f'graph{i}.csv')
    for mask in [-1,0,1,2,4,5,8,32,47]:
        x=sorted(float(r['us'])for r in g if int(r['mask'])==mask)
        assert len(x)==41
        rows.append(dict(card=i,mask=mask,us=x[20],p95=x[38]))
write('graph.csv',rows)
rows=[]
for record in (root/'recall.txt').read_text().splitlines():
    d=record.split()
    rows.append(dict(zip('group task depth stops old expanded reranked acquired displaced external_top1 correct_top1 recovered16 mean_abs_edge max_abs_edge'.split(),d,strict=True)))
write('recall.csv',rows)
data=read('shadow.csv')
rows=[]
for m,k in sorted({(x['mask'],x['keep']) for x in data}):
    for g in ['train','test','hold','independent','all']:
        z=[x for x in data if x['mask']==m and x['keep']==k and (x['group']==g or g=='all' or (g=='independent' and x['group']!='train'))]
        t=lambda a:sum(int(r[a])for r in z)
        pct=100*t('delta')/(t('sum')-t('delta')+t('n'))
        rows.append(dict(mask=m,keep=k,split=g,n=t('n'),delta=t('delta'),wins=t('wins'),losses=t('losses'),proxy_pct=round(pct,4),budget_us_at_15ms=round(150*pct,2)))
write('shadow-total.csv',rows)
for r in rows:
    if r['split']=='independent':print(*r.values())
