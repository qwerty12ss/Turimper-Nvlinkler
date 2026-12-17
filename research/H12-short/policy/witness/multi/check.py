from train import *
settings={
 'pair':[2,1,6,6,3,0],
 'pair_recent':[2,0,6,6,3,0],
 'three':[3,1,6,6,3,0],
 'seven':[7,1,6,6,3,0],
 'pair_exact':[2,1,0,6,3,0],
 'pair_weak':[2,1,6,4,2,0]
}
s=json.dumps(settings,indent=2);lock=DIR/'settings.json'
if not lock.exists():lock.write_text(s)
assert s==lock.read_text()
rows=[]
for arm,ref in ((30,P22),(31,P23)):
    for name in ['seo','scene','guide','jsonedit']:
        d=Task(name);a=predict(d,ref)
        old=w.predict(d,ref[:48]*np.r_[np.ones(42,np.float32),np.zeros(6,np.float32)])
        for variant,vals in settings.items():
            v=ref.copy();v[56:56+len(vals)]=vals
            b=predict(d,v)
            for tag in (('train','inner') if name in ('seo','scene') else ('valid',)):
                mask=getattr(d,tag);delta=(b-a)[mask]
                rows.append(dict(arm=arm,name=name,split=tag,variant=variant,n=int(mask.sum()),old=int(a[mask].sum()),net=int(delta.sum()),total=int((b-old)[mask].sum()),wins=int((delta>0).sum()),loss=int((delta<0).sum()),gain=int(delta[delta>0].sum()),cost=int(-delta[delta<0].sum()),us=round(float(16000*delta.sum()/(a[mask].sum()+mask.sum())),3)))
    save('witness/multi/check.csv',rows)
    for variant in settings:
        r=[x for x in rows if x['arm']==arm and x['variant']==variant]
        print(arm,variant,*[x['net'] for x in r],sum(x['net'] for x in r[-2:]),sum(x['total'] for x in r[-2:]))
