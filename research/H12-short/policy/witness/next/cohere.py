from backward import *
def train():
    data=[Task(k) for k in ('seo','scene')]
    feat=[features(d) for d in data]
    rows=[]
    for arm in (40,24):
        ref=policy(arm);baseline=[predict(d,ref) for d in data]
        for name in ('best','high','cross','lse','mono'):
            for strength in (.08,.15,.25):
                for gate in range(5):
                    for protected in (0,1):
                        v=ref.copy();v[72:75]=[strength,gate,protected]
                        trial=[predict(d,v,z[name]) for d,z in zip(data,feat)]
                        rows.append(dict(arm=arm,**evaluate(data,baseline,trial,f'{name}_{strength}_{gate}_{protected}')))
        save('witness/next/cohere.csv',rows)
        a=[x for x in rows if x['arm']==arm and min(x[k] for k in ('train_seo','train_scene','inner_seo','inner_scene'))>=0 and x['inner']>0]
        for x in sorted(a,key=lambda y:-(y['train_mean']+y['train_min']))[:8]:print(*x.values())
if __name__=='__main__':train()
