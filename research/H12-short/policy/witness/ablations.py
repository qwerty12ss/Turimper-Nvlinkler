from test import *
train=[Task(k) for k in ['seo','scene']]
rows=[]
for arm,ref in ((3,P3),(10,P10)):
    base=[predict(d,ref) for d in train]
    configs=[]
    for kind in (1,2):
        for gain in (4.,5.,6.,7.,8.,12.):
            for add in (-.5,0,.5,31.):
                configs.append([kind,gain,add,0,0,0])
    for flag in range(10):
        for root in (0,1):
            configs.append([1,6,0,flag,0,root])
    configs.extend([[1,0,0,0,0,0],[1,6,0,0,1,0],[1,0,31,0,0,0]])
    for p in configs:
        v=ref.copy();v[42:]=p
        rows.append(dict(arm=arm,**score(train,base,'_'.join(map(str,p)),v)))
    for x in sorted([a for a in rows if a['arm']==arm],key=lambda y:-(y['train']+y['inner']))[:10]:
        print(*x.values())
save('witness/ablation.csv',rows)
