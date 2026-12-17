from pathlib import Path
import numpy as np,ctypes as C,sys,csv,hashlib,json
DIR=Path(__file__).parent.resolve()
sys.path.insert(0,str(DIR.parent))
import test as w
from screen import fit,Task,save
lib=C.CDLL(str(DIR/'next.so'))
lib.replay.argtypes=[C.c_int]+[C.c_void_p]*7;lib.replay.restype=C.c_int
def policy(arm):
    v=np.zeros(96,np.float32)
    v[:48]=w.P10 if arm in (10,23,25,27,31,35,41) else w.P3
    if arm>=22:v[42:48]=[1,6 if arm not in (24,25) else 4,0,0,0,1]
    if arm in (16,26,27,34,35,46):v[46]=2
    if arm>=30:v[48:54]=[6,3,0,0,1,1]
    if arm>=40:v[64:71]=[2,1,3,-1,0,0,1.1]
    return v
def predict(d,opt,adj=None,diag=False):
    buf=np.empty((d.n,3),np.int32)
    if adj is not None:assert adj.shape==(d.n,7,16) and adj.dtype==np.float32 and adj.flags.c_contiguous
    info=np.full((d.n,7,24),-1,np.float32) if diag else None
    assert not lib.replay(d.n,d.raw.ctypes.data,d.gz.ctypes.data,fit.ctypes.data,opt.ctypes.data,buf.ctypes.data,info.ctypes.data if diag else None,adj.ctypes.data if adj is not None else None)
    if diag:return buf[:,0],info
    return buf[:,0]
def evaluate(train,ref,trial,tag):
    measures={}
    for part in ('train','inner'):
        rec=[w.sh.score(d,b,c,part) for d,b,c in zip(train,ref,trial)]
        for d,r in zip(train,rec):measures[part+'_'+d.name]=r[0]
        measures[part]=sum(r[0] for r in rec);measures[part+'_n']=sum(r[2] for r in rec)
        measures[part+'_mean']=round(sum(r[1] for r in rec)*.5,4)
        measures[part+'_min']=round(min(r[1] for r in rec),4)
    return dict(name=tag,**measures)
def live():
    rows=[];root=DIR.parents[2]/'runs'
    for name in ['r3-tree','r3-treehold','r3-fit-c']:
        data=list(csv.DictReader(open(root/name/'summary.csv')))
        for r in data:
            case=r['case'];arm=r['variant']
            if arm not in ('base','p3','p10','p16','p22','p24','p25','p26','p28','p3_tmp60'):continue
            base=next(x for x in data if x['case']==case and x['variant']=='base')
            rows.append(dict(group=name,case=case,arm=arm,n=int(r['n']),windows=int(float(r['windows'])),accepted=int(float(r['accepted'])),score=round(float(r['accept']),3),win_ms=round(float(r['window']),4),tps=round(float(r['tps']),4),saved=int(float(base['windows'])-float(r['windows'])),diff_pct=round(float(r['speed_pct']),3),mismatch=int(r['id_mismatch'])))
    save('witness/next/live.csv',rows)
def initial():
    train=[Task(k) for k in ['seo','scene']]
    rows=[]
    for arm in (3,22,24,30,40):
        for d in train:
            v=policy(arm)
            b,x=predict(d,v,diag=True)
            if arm in (3,22,24):assert np.array_equal(b,w.predict(d,v[:48]))
            f=x[d.train];f=f[f[:,:,0]>=0]
            for tag in [-1,0,1,2,3,4,5]:
                z=f if tag<0 else f[f[:,19]==tag]
                if not len(z):continue
                end=z[:,2]<0
                rec=dict(arm=arm,task=d.name,tag=tag,seen=len(z),raw=int(z[:,20].sum()),suggested=int((z[:,18]>=0).sum()),right=int(z[:,9].sum()),inserts=int(z[:,10].sum()),accepted_inserts=int(z[:,17].sum()),after_insert=int(z[:,16].sum()),stopped_after_insert=int(z[end,16].sum()),stopped_after_insert_in16=int((z[end,16]*z[end,20]).sum()),natural=int((z[:,21]==0).sum()),stop=int(end.sum()),missing_at_stop=int((z[end,1]<0).sum()),with_space_at_stop=int((z[end,0]>0).sum()))
                rows.append(rec)
                if tag<0:print(*rec.values())
    save('witness/next/diagnosis.csv',rows)
if __name__=='__main__':live();initial()
