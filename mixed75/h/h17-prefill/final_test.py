"""Reproduce the two production paths and their shape guards on the CMP."""
from sweep import *
import sys,math
os.environ['VLLM_QWEN4_SM75_GDN_WARPS']='8'
sys.path[:0]=[str(B/'candidate'),str(X)]
import pipeline14,pp17,select9
from collections import Counter
import hashlib
def enable(mode):
    pp17.begin(dict(prefill17=mode,gdn14='packed',q14='01'))
def index(step,rank,cases,writer):
    width=step*1152
    cut=2368 if width>=16384 else 2304
    start,rows=(0,cut) if rank==0 else (cut,4608-cut)
    q=t.randn((rows,4,128),device='cuda',dtype=t.float16)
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
                if compact:call(base,a,k,table.view(1,-1),v,z,o,m,n,width,kb,page,3)
                else:call(pre,a,k,table,v,z,n,width,kb,page,1,2)
                golden=z.clone();z.zero_()
                call(fastdense,a,k,table,v,z,m,n,width,kb,page)
                assert t.equal(golden.view(t.int32),z.view(t.int32)),(step,i,'score')
            if method:
                assert pp17.select(a,k.unsqueeze(2),table.view(1,-1),v,z,o,m,2,49152,select9.choose)
            elif compact:
                call(base,a,k,table,v,z,o,m,n,width,kb,page,2)
            else:
                call(pre,a,k,table,v,z,n,width,kb,page,1,2)
                select9.choose(z,v,o)
    if cases=='ties':q.zero_()
    run(0,True);ref=ids.clone()
    for _ in range(2):
        ids.fill_(-9); run(1)
        assert t.equal(ids,ref),(step,rank,'selection',int((ref!=ids).sum()))
    assert not pp17.select(q,k,table.view(1,-1),vis,buf[:64].view(1,-1),ids,m,2,49152,select9.choose)
    if cases=='ties':return
    stats=[[],[]]
    for j in range(7):
        for i in rng.sample([0,1],2):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record();run(i);b.record();b.synchronize()
            stats[i].append(a.elapsed_time(b))
    writer.writerow([step,rank,rows,width,batch,int(compact),int(vis.sum()),*map(st.median,stats),*stats[0],*stats[1]])
def gdn():
    t.manual_seed(881)
    def f(*a):return t.randn(*a,device='cuda')
    init=f(1,16,128,128)*.2
    for j in range(4):
        q,k0=[t.nn.functional.normalize(f(1,4608,8,128),dim=-1).half() for _ in range(2)]
        v=f(1,4608,16,128).half()
        g=-t.rand(1,4608,16,device='cuda')*.08
        b=t.sigmoid(f(*g.shape))
        if j==1:g.zero_();b.fill_(.7)
        if j==2:q[:,1::3].zero_();k0[:,::2].zero_();b[:,::7].zero_()
        if j==3:g.fill_(-100);v[:,::3].zero_()
        args=(q,k0,v,g,b);scale=128**-.5
        a1,a2=init.clone(),init.clone()
        def issue(i):
            return pp17.scan('gdn_forward',(*args,a2,scale),{}) if i else pipeline14.gdn_forward(*args,a1,scale)
        for rep in range(3):
            a1.copy_(init);a2.copy_(init)
            for x in range(3):
                r,z=issue(0),issue(1)
                assert z[1].data_ptr()==a2.data_ptr()
                for lhs,rhs in zip(r,z):
                    assert t.isfinite(lhs).all() and t.equal(lhs.view(t.uint8),rhs.view(t.uint8))
            if rep==0:gold=[e.clone() for e in z]
            else:assert all(t.equal(h.view(t.uint8),y.view(t.uint8)) for h,y in zip(gold,z))
        assert pp17.scan('gdn_forward_varlen',(*args,a2,scale),{}) is None
        assert pp17.scan('gdn_forward',(q[:,:8],k0,v,g,b,a2,scale),{}) is None
        assert pp17.scan('gdn_forward',(*args,None,scale),{}) is None
        assert pp17.scan('gdn_forward',(*args,a2.half(),scale),{}) is None
        print('GDN',j,'exact x3 chained x3 repeats',flush=True)
        if j:continue
        with open('scan_final.csv','w') as f0:
            w=csv.writer(f0);w.writerow(['pair','method','ms'])
            for p in range(43):
                for i in rng.sample([0,1],2):
                    a1.copy_(init);a2.copy_(init)
                    start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(10):issue(i)
                    end.record();end.synchronize()
                    if p>=6:w.writerow([p-6,i,start.elapsed_time(end)/10])
if __name__=='__main__':
    assert __debug__
    fastdense=load(B/'candidate/pp17_index.so','dense',6,4)
    t.manual_seed(9456);k.normal_()
    enable(3);gdn()
    with open('index_final.csv','w') as f:
        out=csv.writer(f);out.writerow(['step','rank','rows','width','batch','compact','valid','H17','C4']+[n+str(i) for n in ('a','b') for i in range(7)])
        for step in (4,28,43,113,118):
            index(step,0,'ties',out);print('ties',step,'ok',flush=True)
        for step in range(4,114):
            for rank in [0,1]:index(step,rank,'normal',out)
            if step%5==0 or step==113:print(step,'ok',flush=True);f.flush()
    pp17.finish()
    print('PASS',flush=True)
