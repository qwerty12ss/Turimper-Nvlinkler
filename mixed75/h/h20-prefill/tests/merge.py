import os,sys,ctypes as c,time,random,statistics as st,csv
from pathlib import Path
import torch as t
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.moe_fused_mul_sum import moe_fused_mul_sum
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
import repeat75
dev=int(sys.argv[1])
t.cuda.set_device(dev)
assert t.cuda.get_device_capability()==(7,5)
print(t.cuda.get_device_name(),dev)
f=Path(os.environ['F']);y=Path(os.environ['Y'])
lib=c.CDLL(str(y/'mix.so'));P=c.c_void_p
lib.merge.argtypes=[P]*6+[c.c_int,P];lib.stable.argtypes=[P]*3+[c.c_int,P]
stream=t.cuda.current_stream().cuda_stream
t.manual_seed(2200+dev); rand=random.Random(384+dev)
def ptr(*xs):return [z.data_ptr() for z in xs]
def timepair(fs,reps,kind,sample):
    events=[]
    for f0 in fs.values():f0();f0()
    for i in range(34):
        for name in rand.sample(list(fs),len(fs)):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record()
            for j in range(reps):fs[name]()
            b.record()
            if i>=3:events.append((i,name,a,b))
    t.cuda.synchronize()
    stats={m:[] for m in fs}
    for i,name,a,b in events:
        val=a.elapsed_time(b)*1000/reps
        stats[name].append(val);csvout.writerow([kind,sample,i,name,val])
    print(kind,sample,'us',{k:round(st.median(v),2) for k,v in stats.items()})
def test(z):
    n=4608
    u=t.randperm(256,device='cuda').int()
    m=t.where(u<80,u,-1);inv=t.where(m<0,u,-1)
    ids=t.randint(0,256,(n,8),dtype=t.int32,device='cuda')
    if z==1:ids[::2,:4]=0;ids[:700]=u.argmin()
    if z==2:ids[:]=u.argmin()
    if z==3:ids[:]=u.argmax()
    if z==4:ids[::3,:6]=-1
    if z==5:ids[0]=u.argmax();ids[1:]=u.argmin()
    w=t.softmax(t.randn((n,8),device='cuda'),dim=1)
    x4,x8=[t.randn((n,8,2048),dtype=t.float16,device='cuda') for i in range(2)]
    valid4=(ids>=0)&(m[ids.long()]>=0)
    x4[~valid4]=float('nan');x8[(ids<0)|valid4]=float('nan')
    ref,buf,out=[x4.new_empty(n,2048) for i in range(3)]
    def prior():
        ops.moe_sum(x4,buf,ids,m)
        moe_fused_mul_sum(x8,w,ref,ids,inv)
        ref.add_(buf)
    prior();assert t.isfinite(ref).all()
    def fast(i):
        assert not lib.merge(*ptr(x8,x4,ids,m,w,out),i,stream)
    for i in (0,1,2):
        fast(i)
        print('merge',z,i,'changed',int((ref.view(t.int16)!=out.view(t.int16)).sum()),'max',float((ref-out).abs().max()))
    if z<2:timepair({'ref':prior,'a0':lambda:fast(0),'a1':lambda:fast(1)},5,'mix',z)
    rows,ex,count=moe_align_block_size(ids,64,256,m,ignore_invalid_experts=True)
    ref1=rows.clone()
    trows=rows.clone()
    def before():repeat75.sort_routes(ref1,ex,count,64,n*8)
    def after():assert not lib.stable(*ptr(trows,ex,count),ex.numel(),stream)
    before();after()
    h=int(count.item())
    print('stable',z,h,int((trows[:h]!=ref1[:h]).sum()),int((trows[h:]!=rows[h:]).sum()))
    assert t.equal(trows,ref1)
    if z<2:timepair({'ref':before,'b0':after},7,'sort',z)
with open(f/'data'/f'merge-{dev}.csv','w') as fo:
    csvout=csv.writer(fo,lineterminator='\n');csvout.writerow(['kind','sample','i','method','us'])
    for z in range(6):test(z)
print('COMPLETE')
