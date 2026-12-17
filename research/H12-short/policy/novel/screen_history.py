from pathlib import Path
import numpy as np,ctypes as C,sys,csv,hashlib
HERE=Path(__file__).parent.resolve()
sys.path.insert(0,str(HERE.parent))
from screen import fit,Task
from freeze import labels,vector
lib=C.CDLL(str(HERE/'history.so'))
lib.replay.argtypes=[C.c_int]+[C.c_void_p]*6;lib.replay.restype=C.c_int
DEFAULT=vector(*labels['W7EI'])
DEFAULT[27:42]=[1,.5,0,1.5,.5,1,1,1,1,1,1,1,31,1,0]
def predict(d,opt):
    buf=np.empty((d.n,3),np.int32)
    assert not lib.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,None)
    return buf[:,0]
def score(d,old,new,part):
    mask=getattr(d,part);deltas=(new-old)[mask];valid=old[mask]
    return int(deltas.sum()),float(100*deltas.sum()/(len(valid)+valid.sum())),int((deltas!=0).sum())
def tune():
    tasks=[Task(n) for n in ('seo','scene')]
    base=[d.predict(DEFAULT)[0] for d in tasks]
    for b,d in zip(base,tasks):assert np.array_equal(b,predict(d,DEFAULT))
    rows=[]
    def test(name,vals):
        p=DEFAULT.copy()
        for k,v in vals.items():p[k]=v
        new=[predict(d,p) for d in tasks]
        train=[score(d,b,x,'train') for d,b,x in zip(tasks,base,new)]
        tail=[score(d,b,x,'inner') for d,b,x in zip(tasks,base,new)]
        rows.append(dict(name=name,train=round(sum(x[1] for x in train)/2,4),inner=round(sum(x[1] for x in tail)/2,4),seo=train[0][0],scene=train[1][0],seo_tail=tail[0][0],scene_tail=tail[1][0],changed=sum(x[2] for x in train+tail),total=sum(x[0] for x in train+tail)))
    for req in (1,2):
        for cred in (0.,.5,1.):
            for z in (.1,.25,.5):
                for add in (31.,-4.,-3.,-2.,-1.):
                    test(f'unigram_{req}_{cred}_{z}_{add}',{27:req,28:cred,29:z,39:add})
    for idx,tag in enumerate(['noisy','consistent','new','bigram','four','long','run'],32):
        for factor in (0,.25,.5,.75,.9,1.1,1.25,1.5,2):
            test(f'{tag}_{factor}',{idx:factor})
    for ratio in (.25,.5,.75,1.):
        for noise in (0.,.25,.5,.75):
            for stable in (1.,1.25,1.5):
                test(f'conf_{ratio}_{noise}_{stable}',{31:ratio,32:noise,33:stable})
    for x in [0,.2,.3,.5,1.02,1.35,1.67,2.,2.15,3.8,20.]:
        test(f'insert_{x}',{40:x})
    with open(HERE/'history-train.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('Top training by class, with internal results')
    for g in dict.fromkeys(r['name'].split('_')[0] for r in rows):
        r=sorted([r for r in rows if r['name'].startswith(g+'_')],key=lambda r:-r['train'])[0]
        print(*r.values())
    print('Passing changes')
    for r in sorted(rows,key=lambda a:-a['train']):
        if min(r['seo'],r['scene'],r['seo_tail'],r['scene_tail'])>=0 and r['total']>=5 and r['train']>0 and r['inner']>0:print(*r.values())
if __name__=='__main__':tune()
