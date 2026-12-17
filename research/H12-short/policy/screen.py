from pathlib import Path
import numpy as np,ctypes as C,os,sys,json,hashlib,csv,time
ROOT=Path(__file__).parent.resolve()
PERF=ROOT.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance'
FIT=PERF/'tp2-H10-combo-1215/draft-prod/src/draft_fit.bin'
assert hashlib.sha256(FIT.read_bytes()).hexdigest()=='89dc8bfe0aef4b19fbdeb6ee80ad09aaa1779cfd5e73f8a33f79b4ef75be2fb9'
fit=np.fromfile(FIT,'<f4')
LIB=C.CDLL(str(ROOT/'replay.so'))
LIB.replay.argtypes=[C.c_int]+[C.c_void_p]*6
LIB.replay.restype=C.c_int
DEFAULT=np.ones(48,np.float32)
DEFAULT[:17]=[1,-.2,1.1,1,0,0,0,0,1,1,1,1,1,1,1,1,4]
TRACE=Path(os.environ.get('t','/dev/shm/h11-k7.2RM4U9'))
def save(fn,rows):
    with open(ROOT/fn,'w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
class Task:
    def __init__(self,name):
        self.name=name
        path,=TRACE.glob(f'{name}-*/trace.raw')
        self.raw=r=np.memmap(path,dtype='<i4',mode='r').reshape(-1,2169)
        self.n=len(r)
        self.count=r[:,2168]
        assert self.count.min()>=1 and self.count.max()<=8 and np.isfinite(r[:,112:2016].view(np.float32)).all()
        begin=np.cumsum(self.count)-self.count
        stream=r[:,2160:2168][np.arange(8)[None,:]<self.count[:,None]]
        assert (r[1:,2152]==stream[begin[1:]-1]).all()
        self.valid=begin+7<=len(stream)
        boundary=int(.75*self.n)
        self.train=self.valid&(np.arange(self.n)<boundary)&(begin+7<=begin[boundary])
        self.inner=self.valid&(np.arange(self.n)>=boundary)
        self.gz=np.pad(stream,(0,7),constant_values=-1)[begin[:,None]+np.arange(7)]
        self.baseline,self.diag=self.predict(diag=True)
        assert not self.base_mis and np.array_equal(self.baseline[self.valid],self.count[self.valid]-1),name
    def predict(self,opt=DEFAULT,diag=False):
        assert opt.shape==DEFAULT.shape and opt.dtype==np.float32 and opt.flags.c_contiguous
        results=np.empty((self.n,3),'<i4')
        info=np.full((self.n,7,24),-1,np.float32) if diag else None
        rc=LIB.replay(self.n,*[None if v is None else v.ctypes.data for v in (self.raw,self.gz,fit,opt,results,info)])
        assert not rc,rc
        if diag:self.base_mis=int(results[:,1].sum())
        return results[:,0],info
    def score(self,pred,part):
        mask=getattr(self,part)
        delta=pred[mask]-self.baseline[mask]
        n=mask.sum();a=self.baseline[mask].sum();b=pred[mask].sum()
        return dict(n=int(n),old=int(a),new=int(b),net=int(b-a),wins=int((delta>0).sum()),loss=int((delta<0).sum()),gain=int(delta[delta>0].sum()),cost=int(-delta[delta<0].sum()),pct_pt=round(float(100*(b-a)/(7*n)),5),useful=round(float(100*(b-a)/(a+n)),5),margin_us=round(float(16000*(b-a)/(a+n)),4))
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene'):
        task=Task(name)
        a=task.diag[task.train]
        p=a[a[:,:,0]>=0]
        print(name,task.n,'train',task.score(task.baseline,'train'))
        d=np.nonzero(a[:,:,0]>=0)[1]
        num=p[:,0];hit=p[:,2]>=0;eligible=p[:,1]>=0;rank=p[:,11];stop=~hit
        print('visits,stops,in16,nochild,nochildtop1,top4miss,w5miss,side,side+nochild')
        print(len(p),stop.sum(),(stop&eligible).sum(),(stop&(num==0)).sum(),(stop&(num==0)&(rank==0)).sum(),(stop&(rank<4)).sum(),(stop&(rank==4)).sum(),(stop&(p[:,3]==1)).sum(),(stop&(num==0)&(p[:,3]==1)).sum())
        for label,field in [('history',p[:,7]),('branch',p[:,3]),('bin',p[:,6]),('depth',d),('width',num)]:
            for v in np.unique(field):
                m=field==v
                rows.append(dict(task=name,group=label,bucket=int(v),visits=int(m.sum()),hits=int(hit[m].sum()),top1=round(float((rank[m]==0).mean()),4),in16=round(float(eligible[m].mean()),4),mean_weight=round(float(p[m,4].mean()),4),predicted=round(float((p[m,4]*p[m,12]).mean()),4),suffix=round(float(p[m,9].mean()),4),injected=int(p[m,10].sum()),inj_ok=int((p[m,10]*p[m,9]).sum())))
    save('train-stat.csv',rows)
