"""One layer of H17 QSA index selection, both shard shapes, full 4608-token chunks."""
from pathlib import Path
import torch as t
import os,ctypes as ct,random,csv,statistics as st
X=Path(os.environ['X']); B=Path(os.environ['B'])
assert t.cuda.device_count()==1 and 'CMP 50HX' in t.cuda.get_device_name()
P=ct.c_void_p
def load(path,name,np,ni):
    f=getattr(ct.CDLL(str(path)),name)
    f.argtypes=[P]*np+[ct.c_int]*ni+[P];f.restype=ct.c_int
    return f
base=load(X/'qsa14_01.so','pre11',7,5)
if __name__ == "__main__":alt=load(B/'index.so','run',8,5)
pre=load(X/'.build/libprefill.so','run_prefill',5,6)
sel=load(X/'pre9.so','pre9',3,3)
if __name__ == "__main__":dense=load(B/'index.so','dense',6,4)
stream=t.cuda.current_stream().cuda_stream
def call(f,*args):
    rc=f(*(x.data_ptr() if t.is_tensor(x) else x for x in args),stream)
    if rc:raise RuntimeError(rc)
t.manual_seed(8745); rng=random.Random(222)
page=576; kb=6635520; pages=284
table=t.randperm(pages,dtype=t.int32,device='cuda')
k=t.empty_strided((pages,page,128),(kb,128,1),device='cuda',dtype=t.float16)
k.normal_()
buf=t.empty(1<<24,device='cuda')
m=t.empty(1<<20,device='cuda',dtype=t.uint8)
def job(step,rank,rounds,out,kind='normal'):
    width=step*1152
    cut=2368 if width>=16384 else 2304
    start,rows=(0,cut) if rank==0 else (cut,4608-cut)
    q=t.randn((rows,4,128),device='cuda',dtype=t.float16)
    if kind=='ties':q.zero_()
    vis=(t.arange(start+1,start+rows+1,device='cuda',dtype=t.int32)//4)+width-1152
    ids=t.empty(rows,512,device='cuda',dtype=t.int32)
    batch=(buf.numel()//width//16)*16
    compact=width>=49152
    def run(method,verify=False):
        for i in range(0,rows,batch):
            n=min(batch,rows-i)
            a=q[i:i+n];v=vis[i:i+n];o=ids[i:i+n]
            z=buf[:n*width].view(n,width)
            if verify:
                z.zero_()
                if compact:call(base,a,k,table,v,z,o,m,n,width,kb,page,3)
                else:call(pre,a,k,table,v,z,n,width,kb,page,1,2)
                golden=z.clone();z.zero_()
                call(dense,a,k,table,v,z,m,n,width,kb,page)
                assert t.equal(golden.view(t.int32),z.view(t.int32)),(step,i,'score')
            if compact:
                if method:call(alt,a,k,table,v,z,o,m,None,n,width,kb,page,3)
                else:call(base,a,k,table,v,z,o,m,n,width,kb,page,2)
            else:
                if method:call(dense,a,k,table,v,z,m,n,width,kb,page)
                else:call(pre,a,k,table,v,z,n,width,kb,page,1,2)
                call(sel,z,v,o,n,width,1)
    run(0,True);ref=ids.clone()
    for _ in range(2):
        ids.fill_(-9); run(1)
        assert t.equal(ids,ref),(step,rank,'selection',int((ref!=ids).sum()))
    if not rounds:return
    stats=[[],[]]
    for j in range(rounds):
        for i in rng.sample([0,1],2):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record();run(i);b.record();b.synchronize()
            stats[i].append(a.elapsed_time(b))
    out.writerow([step,rank,rows,width,batch,int(compact),int(vis.sum()),*map(st.median,stats),*stats[0],*stats[1]])
if __name__=='__main__':
    rounds=7
    with open('sweep.csv','w') as f:
        out=csv.writer(f);out.writerow(['step','rank','rows','width','batch','compact','valid','H17','C2']+[n+str(i) for n in ('a','b') for i in range(rounds)])
        for step in (4,28,43,113,118):
            job(step,0,0,out,'ties')
            print('ties',step,'ok',flush=True)
        for step in range(4,114):
            for rank in [0,1]:job(step,rank,rounds,out)
            if step%5==0 or step==113:print(step,'ok',flush=True);f.flush()
