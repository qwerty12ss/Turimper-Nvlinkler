from pathlib import Path
import numpy as np,ctypes as C,sys,csv,hashlib,json
DIR=Path(__file__).parent.resolve()
sys.path.insert(0,str(DIR.parent/'novel'))
import screen_history as sh
from screen import fit,Task,save
lib=C.CDLL(str(DIR/'witness.so'))
lib.replay.argtypes=[C.c_int]+[C.c_void_p]*6;lib.replay.restype=C.c_int
P3=sh.DEFAULT.copy();P3[42:]=0
P10=P3.copy();P10[27:30]=[2,.5,.5];P10[39]=-2
def predict(d,opt):
    buf=np.empty((d.n,3),np.int32)
    assert not lib.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,None)
    return buf[:,0]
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
    rows=[]
    base=[predict(d,P3) for d in train]
    for kind in (1,2):
        for gain in (0.,1.,2.,3.,4.,6.,8.):
            for add in (31.,-3.,-2.,-1.,0.,1.,2.,3.,4.,6.):
                v=P3.copy()
                v[42:45]=[kind,gain,add]
                rows.append(score(train,base,f'{kind}_{gain}_{add}',v))
    save('witness/train.csv',rows)
    for x in sorted(rows,key=lambda y:-(y['train_mean']+y['train_min']))[:10]:
        print(*x.values())
    print('Train + inner')
    for x in sorted(rows,key=lambda y:-y['train'])[:10]:print(*x.values())
if __name__=='__main__':initial()
