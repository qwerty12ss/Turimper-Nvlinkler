from pathlib import Path
import csv,statistics as st
d=Path('data')
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with (d/name).open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys());out.writeheader();out.writerows(rows)
result=[]
for k in (128,256,512):
    a=read(d/f'plan-freshpilotk{k}m24001-0.csv')
    for rank in [0,1]:
        for tag in ['pilot','again']:
            assert read(d/f'plan-fresh{tag}k{k}m24001-{rank}.csv')==a
    rows=sum(int(r['original']) for r in a)
    removed=sum(int(r['m32']) for r in a)
    assert all(int(r['original'])==int(r['m64'])+int(r['m32'])*2 for r in a)
    result.append(dict(k=k,calls=len(a),aligned_rows=rows,removed=removed,pct=100*removed/rows,flops_saved_per_gpu=2*2048*512*removed))
save('work24.csv',result)
result=[]
for path in sorted(d.glob('*24-?.csv')):
    if path.name.startswith(('plan','moe24','dual24')):continue
    a=read(path)
    for op,case in sorted(set((r['sub'],r['case']) for r in a)):
        groups={}
        for row in a:
            if row['sub']==op and row['case']==case:
                assert not int(row['changed'])
                groups.setdefault(row['name'],[]).append(float(row['us']))
        ref=st.median(groups['base'])
        for name,values in groups.items():
            val=st.median(values)
            result.append(dict(test=path.stem,op=op,case=case,name=name,rep=len(values),us=val,saved_pct=100*(1-val/ref)))
save('micro24.csv',result)
