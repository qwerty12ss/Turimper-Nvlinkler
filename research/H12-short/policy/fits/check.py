from selection import *
lock=json.loads((HERE/'frozen.json').read_text())
assert len(lock)<=6
rows=[]
for name in ['seo','scene','jsonedit','guide']:
    t=Task(name)
    for x in lock:
        raw=(HERE/(x['name']+'.bin')).read_bytes()
        assert len(raw)==240 and digest(raw)==x['sha256']
        theta=np.frombuffer(raw,'<f4')
        assert np.array_equal(theta[:8],fit[:8])
        arm=x['arm']
        stock=run(t,arm)
        pred=run(t,arm,theta)
        for part in (('train','inner') if name in ('seo','scene') else ('valid',)):
            m=getattr(t,part);d=pred[m]-stock[m]
            w=int(m.sum());a=int(stock[m].sum());b=int(pred[m].sum());h=int(t.baseline[m].sum())
            rows.append(dict(name=x['name'],arm=arm,task=name,part=part,windows=w,H11K=h,policy=a,new=b,net=b-a,
                  wins=int((d>0).sum()),loss=int((d<0).sum()),gain=int(d[d>0].sum()),cost=int(-d[d<0].sum()),
                  delta_pp=round(100*(b-a)/(7*w),5),delta_useful=round(100*(b-a)/(w+a),5),net_H11K=b-h,
                  delta_pp_H11K=round(100*(b-h)/(7*w),5),delta_useful_H11K=round(100*(b-h)/(w+h),5)))
write_csv('evaluation.csv',rows)
for x in lock:
    y=[r for r in rows if r['name']==x['name'] and r['part']=='valid']
    print(x['name'],x['sha256'][:16],*[r['net'] for r in y],'vs arm',sum(r['net'] for r in y),'vs H11K',sum(r['net_H11K'] for r in y),'changed',sum(r['wins']+r['loss'] for r in y))
