from pathlib import Path
import numpy as np,ctypes as C,sys,csv,hashlib,json
DIR=Path(__file__).parent.resolve()
sys.path.insert(0,str(DIR.parent/'novel'))
import screen_history as sh
from screen import fit,Task,save
lib=C.CDLL(str(DIR/'gap.so'))
lib.replay.argtypes=[C.c_int]+[C.c_void_p]*6;lib.replay.restype=C.c_int
P3=sh.DEFAULT.copy();P3[42:]=0
P10=P3.copy();P10[27:30]=[2,.5,.5];P10[39]=-2
def predict(d,opt,diag=False):
    buf=np.empty((d.n,3),np.int32)
    info=np.full((d.n,7,24),-1,np.float32) if diag else None
    assert not lib.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,info.ctypes.data if diag else None)
    if diag:return buf[:,0],info
    return buf[:,0]
def group(train):
    rows=[]
    for d in train:
        a,di=predict(d,P3,True)
        x=di[d.train];x=x[(x[:,:,0]>=0)&(x[:,:,22]>0)]
        for b in (-1,0,1):
            for k in (-1,0,1,2,3):
                for f,level in enumerate(['<4','4..6','6..9','9+']):
                    y=x[((b<0)|(x[:,3]==b))&((k<0)|(x[:,19]==k))&(np.digitize(x[:,16],[4,6,9])==f)]
                    if not len(y):continue
                    rows.append(dict(task=d.name,side=b,bin=k,level=level,n=len(y),cover=round(float((y[:,1]>=0).mean()),4),expected=round(float(y[:,18].mean()),4),accepted=round(float((y[:,2]>=0).mean()),4)))
    save('gap/cover.csv',rows)
def score(train,base,label,opt):
    rows=['train','inner']
    vals=[predict(d,opt) for d in train]
    measures={}
    for part in rows:
        rec=[sh.score(d,v,w,part) for d,v,w in zip(train,base,vals)]
        for d,r in zip(train,rec):measures[part+'_'+d.name]=r[0]
        measures[part]=sum(r[0] for r in rec);measures[part+'_n']=sum(r[2] for r in rec)
        measures[part+'_mean']=round(sum(r[1] for r in rec)*.5,4)
        measures[part+'_min']=round(min(r[1] for r in rec),4)
    return dict(name=label,**measures)
def initial():
    train=[Task(k) for k in ['seo','scene']]
    for d in train:
        for x in (P3,P10):assert np.array_equal(sh.predict(d,x),predict(d,x))
    group(train)
    rows=[]
    base=[predict(d,P3) for d in train]
    for signal in range(8):
        for limit in (0,1,2):
            for loc in (45,46):
                for delta in (-.12,-.06,.04,.08,.12,.20):
                    v=P3.copy()
                    v[42:44]=[signal,limit];v[loc]=delta
                    rows.append(score(train,base,f'{signal}_{limit}_{loc}_{delta}',v))
    save('gap/train.csv',rows)
    for x in sorted(rows,key=lambda y:-(y['train_mean']+y['train_min']))[:10]:
        print(*x.values())
    print('Train + inner')
    for x in sorted(rows,key=lambda y:-(y['train_mean']+y['train_min'])):
        if min(x['train_seo'],x['train_scene'],x['inner'])>0 and x['train']+x['inner']>=8:print(*x.values())
if __name__=='__main__':initial()
