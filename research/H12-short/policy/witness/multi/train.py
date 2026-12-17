from pathlib import Path
import numpy as np,ctypes as C,sys,csv,hashlib,json
DIR=Path(__file__).parent.resolve()
sys.path.insert(0,str(DIR.parent))
import test as w
from screen import fit,Task,save
lib=C.CDLL(str(DIR/'multi.so'))
lib.replay.argtypes=[C.c_int]+[C.c_void_p]*6;lib.replay.restype=C.c_int
P22=np.zeros(64,np.float32);P22[:48]=w.P3;P22[42:48]=[1,6,0,0,0,1]
P22[48:54]=[6,3,0,0,1,1]
P23=P22.copy();P23[:42]=w.P10[:42]
def predict(d,opt):
    buf=np.empty((d.n,3),np.int32)
    assert not lib.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,None)
    return buf[:,0]
def evaluate(train,ref,base,configs):
    rows=[]
    for rule in configs:
        v=ref.copy();v[56:56+len(rule)]=rule
        vals=[predict(d,v) for d in train];measures={}
        for part in ('train','inner'):
            rec=[w.sh.score(d,b,c,part) for d,b,c in zip(train,base,vals)]
            for d,r in zip(train,rec):measures[part+'_'+d.name]=r[0]
            measures[part]=sum(r[0] for r in rec);measures[part+'_n']=sum(r[2] for r in rec)
            measures[part+'_mean']=round(sum(r[1] for r in rec)*.5,4)
            measures[part+'_min']=round(min(r[1] for r in rec),4)
        rows.append(dict(name='_'.join(map(str,rule)),**measures))
    return rows
from types import ModuleType
baseline=ModuleType('old')
baseline.__file__=str(DIR.parent/'shift/train.py')
exec(Path(baseline.__file__).read_text(),baseline.__dict__)
def initial():
    train=[Task(k) for k in ['seo','scene']]
    for d in train:
        for x in (P22,P23):assert np.array_equal(baseline.predict(d,x[:56]),predict(d,x))
    base=[predict(d,P22) for d in train]
    configs=[]
    for ages in (2,3,7):
        for priority in (0,1,2):
            for gain,weak in ((1,1),(2,1),(3,2),(4,2),(6,3)):
                for inject in (31,-2,0):
                    configs.append([ages,priority,6,gain,weak,inject])
    rows=evaluate(train,P22,base,configs)
    save('witness/multi/train.csv',rows)
    for x in sorted(rows,key=lambda y:-(y['train_mean']+y['train_min']))[:10]:
        print(*x.values())
    print('Train + inner')
    for x in sorted(rows,key=lambda y:-y['train'])[:10]:print(*x.values())
if __name__=='__main__':initial()