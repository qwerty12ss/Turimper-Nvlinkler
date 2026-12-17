from data18 import *
def read(name):return list(csv.DictReader((T/'data'/name).open()))
rows=[]
for file,sets in [('mat.csv',dict(qkvz=(29,'s24'),out=(39,'s29'),qsa=(10,'s24'),head=(1,'h13'))),('hc.csv',{k:(1,'6') for k in ('128','256','512')})]:
    data=read(file)
    for k,(cnt,v) in sets.items():
        modes=list(dict.fromkeys(r['mode'] for r in data if r['key']==k))
        def times(m):return np.array([float(r['us']) for r in data if r['key']==k and r['mode']==m])
        b=times('base')
        for m in modes:
            x=times(m);delta=(b-x)*cnt
            rows.append(dict(group=file[:-4],key=k,reps=len(x),calls=cnt,mode=m,selected=int(m==v),median_us=np.median(x),base_us=np.median(b),median_saved_us=np.median(delta),p10=np.percentile(delta,10),p90=np.percentile(delta,90),wins=sum(delta>0)))
            if m==v:print(k,m,*[round(float(r),2) for r in list(rows[-1].values())[-6:]])
save('summaries.csv',rows)
