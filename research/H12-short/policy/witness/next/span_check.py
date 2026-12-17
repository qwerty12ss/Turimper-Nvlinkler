from span_cpu import *
from input_check import choices
def run():
    settings={
        'middle4':[7,3,2,-2,1,4,2],
        'middle8':[7,3,2,-2,1,8,2],
        'natural4':[8,3,2,31,1,4,2],
        'natural8':[8,3,2,31,1,8,2],
        'middle4h':[7,3,2,-2,1,4,0],
        'middle4p':[7,3,2,-2,1,4,1],
        'pair':[4,3,2,-2,1,0,0],
        'correct':[3,3,2,-2,1,0,0],
    }
    s=json.dumps(settings,indent=2);fn=DIR/'span-lock.json'
    if not fn.exists():fn.write_text(s)
    assert fn.read_text()==s
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=task(name)
        for arm,cfg in ((40,''),(24,''),(50,'even'),(52,'prefer')):
            v=policy(arm if arm<48 else 40)
            if cfg:v[78:87]=choices[cfg]
            a=feed(d,v)
            for key,vals in settings.items():
                opt=v.copy();opt[87:87+len(vals)]=vals
                b,info=linked(d,opt,diag=True)
                for part in (('train','inner') if name in ('seo','scene') else ('valid',)):
                    idx=getattr(d,part);dif=(b-a)[idx];z=info[idx];u=z[z[:,:,19]==7]
                    rows.append(dict(arm=arm,name=name,split=part,variant=key,n=int(idx.sum()),old=int(a[idx].sum()),net=int(dif.sum()),wins=int((dif>0).sum()),loss=int((dif<0).sum()),gain=int(dif[dif>0].sum()),cost=int(-dif[dif<0].sum()),calls=len(u),hits=int(u[:,9].sum()),inserted=int(u[:,10].sum()),accepted_inserts=int(u[:,17].sum())))
    save('witness/next/span-check.csv',rows)
    for arm in (40,24,50,52):
        for key in settings:
            z=[x for x in rows if x['arm']==arm and x['variant']==key]
            print(arm,key,*[x['net'] for x in z],sum(x['net'] for x in z[-2:]))
if __name__=='__main__':run()
