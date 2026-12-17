from input_cpu import *
choices={
'main':[512,1,1,2,7,3,0,.5,.5],
'even':[512,0,1,2,7,3,0,.5,.5],
'fixed':[512,1,1,2,7,4,0,0,0],
'strong':[512,1,1,2,7,4,2,0,0],
'weak':[512,0,1,2,2,2,0,0,0],
'prefer':[512,0,1,2,4,4,0,0,0],
'new':[512,0,1,2,1,4,2,0,0]
}
def run():
    s=json.dumps(choices,indent=2);fn=DIR/'input-lock.json'
    if not fn.exists():fn.write_text(s)
    assert fn.read_text()==s
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=task(name)
        for arm in (40,24,30,46):
            ref=policy(arm);a=predict(d,ref)
            for key,vals in choices.items():
                v=ref.copy();v[78:78+len(vals)]=vals
                b,info=feed(d,v,diag=True)
                for part in (('train','inner') if name in ('seo','scene') else ('valid',)):
                    idx=getattr(d,part);dif=(b-a)[idx];z=info[idx];u=z[z[:,:,19]==6]
                    rows.append(dict(arm=arm,name=name,split=part,variant=key,n=int(idx.sum()),old=int(a[idx].sum()),net=int(dif.sum()),wins=int((dif>0).sum()),loss=int((dif<0).sum()),gain=int(dif[dif>0].sum()),cost=int(-dif[dif<0].sum()),calls=len(u),hits=int(u[:,9].sum()),inserted=int(u[:,10].sum()),accepted_inserts=int(u[:,17].sum())))
    save('witness/next/input-check.csv',rows)
    for arm in (40,24,30,46):
        for key in choices:
            z=[x for x in rows if x['arm']==arm and x['variant']==key]
            print(arm,key,*[x['net'] for x in z],sum(x['net'] for x in z[-2:]))
if __name__=='__main__':run()
