from test import *
settings={
 'witness':[1,6,0,0,0,1],
 'strict':[1,6,0,4,0,1],
 'no_root':[1,6,0,0,0,0],
 'prefix':[2,6,0,0,0,1],
 'low':[1,4,0,0,0,1],
 'bonus':[1,6,31,0,0,1],
}
s=json.dumps(settings,indent=2);lock=DIR/'settings.json'
if not lock.exists():lock.write_text(s)
assert s==lock.read_text()
rows=[]
for arm,ref in ((3,P3),(10,P10)):
    for name in ['seo','scene','guide','jsonedit']:
        d=Task(name);a=predict(d,ref)
        for variant,vals in settings.items():
            v=ref.copy();v[42:]=vals
            b=predict(d,v)
            for tag in (('train','inner') if name in ('seo','scene') else ('valid',)):
                mask=getattr(d,tag);delta=(b-a)[mask]
                rows.append(dict(arm=arm,name=name,split=tag,variant=variant,n=int(mask.sum()),old=int(a[mask].sum()),net=int(delta.sum()),wins=int((delta>0).sum()),loss=int((delta<0).sum()),gain=int(delta[delta>0].sum()),cost=int(-delta[delta<0].sum()),us=round(float(16000*delta.sum()/(a[mask].sum()+mask.sum())),3)))
    save('witness/check.csv',rows)
    for variant in settings:
        r=[x for x in rows if x['arm']==arm and x['variant']==variant]
        print(arm,variant,*[x['net'] for x in r],sum(x['net'] for x in r[-2:]))
