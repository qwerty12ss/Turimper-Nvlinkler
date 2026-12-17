from train import *
train=[Task(k) for k in ['seo','scene']]
base=[predict(d,P22) for d in train]
configs=[[6,3,0,bias,root,first] for root in (1,0) for bias in (0,-1,1) for first in (0,1)]
configs+=[[6,3,0,0,1,1,gate,branch] for gate in (0,.25,1.1,2.3) for branch in (0,1,2)]
configs+=[[6,g,0,0,1,1] for g in (1,2,4,5,6)]
rows=evaluate(train,P22,base,configs)
save('witness/shift/ablate.csv',rows)
for x in rows:print(*x.values())
