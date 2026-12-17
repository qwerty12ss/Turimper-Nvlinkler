from test import *
settings={
 'low12':{42:3,43:1,46:.12},
 'low20':{42:3,43:1,46:.20},
 'low16':{42:3,43:1,46:.16},
 'gap':{42:0,43:1,45:.20}
}
s=json.dumps(settings,indent=2);lock=DIR/'settings.json'
if not lock.exists():lock.write_text(s)
assert s==lock.read_text()
rows=[]
for arm,ref in ((3,P3),(10,P10)):
    for name in ['seo','scene','guide','jsonedit']:
        d=Task(name);a=predict(d,ref)
        for variant,vals in settings.items():
            v=ref.copy()
            for k,val in vals.items():v[k]=val
            b=predict(d,v)
            for tag in (('train','inner') if name in ('seo','scene') else ('valid',)):
                mask=getattr(d,tag);delta=(b-a)[mask]
                rows.append(dict(arm=arm,name=name,split=tag,variant=variant,n=int(mask.sum()),old=int(a[mask].sum()),net=int(delta.sum()),wins=int((delta>0).sum()),loss=int((delta<0).sum()),us=round(float(16000*delta.sum()/(a[mask].sum()+mask.sum())),3)))
    save('gap/check.csv',rows)
    for variant in settings:
        r=[x for x in rows if x['arm']==arm and x['variant']==variant]
        print(arm,variant,*[x['net'] for x in r],sum(x['net'] for x in r[-2:]))
