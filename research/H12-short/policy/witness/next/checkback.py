from backward import *
choices=[
 ['high',.25,4,1],['high',.15,4,1],['lse',.25,4,1],['mono',.25,4,1],['best',.15,4,0],['best',.25,4,1]
]
s=json.dumps(choices,indent=2);fn=DIR/'back-lock.json'
if not fn.exists():fn.write_text(s)
assert fn.read_text()==s
rows=[]
for name in ('seo','scene','guide','jsonedit'):
    d=Task(name);feat=features(d)
    for arm in (40,24):
        ref=policy(arm);a=predict(d,ref)
        for tag,strength,gate,protect in choices:
            key='_'.join(map(str,(tag,strength,gate,protect)))
            v=ref.copy();v[72:75]=[strength,gate,protect]
            b=predict(d,v,feat[tag])
            for part in (('train','inner') if name in ('seo','scene') else ('valid',)):
                idx=getattr(d,part);dif=(b-a)[idx]
                rows.append(dict(arm=arm,name=name,split=part,variant=key,n=int(idx.sum()),old=int(a[idx].sum()),net=int(dif.sum()),wins=int((dif>0).sum()),loss=int((dif<0).sum()),gain=int(dif[dif>0].sum()),cost=int(-dif[dif<0].sum())))
save('witness/next/backcheck.csv',rows)
for arm in (40,24):
    for settings in choices:
        key='_'.join(map(str,settings))
        z=[x for x in rows if x['arm']==arm and x['variant']==key]
        print(arm,key,*[x['net'] for x in z],sum(x['net'] for x in z[-2:]))
