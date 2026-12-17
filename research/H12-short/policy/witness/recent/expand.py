from train import *
train=[Task(k) for k in ['seo','scene']]
base=[predict(d,P22) for d in train]
configs=[[age,1,g,add,0,0,z] for age in (2,3,4,8) for g in (1,2,3,4) for add in (31,-2,-1,0) for z in (0,1.1)]
configs+=[[age,1,3,-1,kind,0,0] for age in (1,2,3,4,8) for kind in (0,1,2,3)]
rows=evaluate(train,P22,base,configs)
save('witness/recent/expand.csv',rows)
for age in (1,2,3,4,8):
    for x in sorted([a for a in rows if int(a['name'].split('_')[0])==age],key=lambda y:-(y['train_mean']+y['train_min']))[:3]:
        print(*x.values())
