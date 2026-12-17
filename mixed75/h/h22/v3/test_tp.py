"""Private two-card SM75 Gloo and CUDA Graph check. No running inference process."""
import os,sys,tempfile,secrets,time,hashlib
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-PAIR-B0,GPU-PAIR-B1'
sys.path.insert(0,os.environ['E'])
sys.path.insert(0,str(Path(__file__).parent/'src'))
import p13,split13
from types import SimpleNamespace as NS
import torch as t
import torch.distributed as dist
import h22_engine as runtime
from h22_fit import *
from h22_protocol import offer,accept
@t.inference_mode()
def run(eng,root,r,rank):
    p=t.randn(8,2048,device='cuda',dtype=t.half)*.012
    s=t.randn(8,2048,device='cuda')
    coeff=t.randn(8,2,2,128,device='cuda',dtype=t.half)[:,1]*.03
    h=(s*t.rsqrt(s.square().mean(-1,keepdim=True)+1e-6)*get('norm.weight').cuda()).half()
    path=t.arange(8,dtype=t.int32,device='cuda')
    gold=t.full((8,),97,dtype=t.int32,device='cuda')
    count=t.tensor([4],device='cuda',dtype=t.int32)
    ids=t.randint(0,V,(7,16),dtype=t.int32,device='cuda')
    ids[:,4]=97
    anchor=t.tensor([97],device='cuda')
    unary=t.randn(7,16,device='cuda')
    state=t.randn_like(s).bfloat16()
    a=t.randn_like(p)*.05
    xin=(state.float()*t.rsqrt(state.float().square().mean(-1,keepdim=True)+1e-6)*eng.op.N.float()).bfloat16().half()
    gu=t.randn((8,6144),device='cuda',dtype=t.half)
    outgu=t.empty_like(gu)
    def prop():
        outgu.copy_(gu)
        eng.op.attention(a,state.view(t.int16))
        eng.op.gating(outgu)
        _,dc=split13.launch(9,xin,eng.w,eng.op.I,True)
        eng.op.pre(xin,dc)
        y=eng.op.down(p,coeff)
        eng.op.norm(s,h)
        eng.op.top(ids,unary,anchor)
        return y
    for _ in range(3):prop()
    t.cuda.synchronize()
    cg=t.cuda.CUDAGraph()
    with t.cuda.graph(cg,stream=r):out=prop()
    digests=[]
    tests=[(1,63,'s','empty'),(2,70,'s','empty'),(4,99,'s','empty'),(7,129,'s','empty'),(7,33,'s','session'),(7,32,'z','project'),(7,1,'z','session'),(7,2,'z','session'),(7,35,'s','session'),(7,98,'s','empty')]
    tests.extend([(8,99,'s','empty'),(16,69,'s','empty'),(32,99,'s','empty'),(56,99,'s','empty'),(63,97,'s','empty'),(63,66,'z','project')])
    tests.extend([(64,97,'s','empty'),(128,97,'s','empty'),(256,97,'s','empty'),(448,97,'s','empty'),(511,97,'s','empty'),(511,67,'z','project')])
    for j,(bits,n,sid,source) in enumerate(tests):
        folder=root/str(j)
        nonce=f'{j+1:032x}'
        ticket=NS(nonce=nonce,project='unrelated' if j==9 else 'p',session=sid,generation=0)
        if rank==0:
            folder.mkdir()
            offer(folder,ticket,bits,period=32,defer=(j>=10))
        dist.barrier()
        eng.start(folder,nonce)
        eng.activate()
        for i in range(n):
            cg.replay()
            if rank==0:eng.teacher=h
            eng.add(gold,path,count)
            if (i+1)%16==0:time.sleep(.04)
        dig=lambda x:hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).digest()
        if bits&504 and n>=64:
            packed=p13.unpack(eng.w)
            dpacked=t.cat([eng.op.J,eng.op.D])
            assert t.equal(dpacked,p13.pack(packed))
            for k,now,old in zip((8,16,32,64,128,256),(eng.op.D,eng.op.I,eng.op.J,eng.op.N,eng.op.T,eng.op.G),eng.op.inner_origin):
                assert bool(t.equal(now.cpu(),old))==bool(not bits&k),(k,bits)
        wanted=eng.op.G[:,rank*3072:(rank+1)*3072].reshape(1,-1)
        assert t.equal(outgu,(gu*wanted).half())
        key=dig(eng.op.N)+dig(eng.op.T)+dig(eng.op.G)+dig(eng.w)+dig(eng.op.I)+dig(eng.op.params)+dig(eng.op.p)+dig(eng.op.c)
        v=t.tensor(list(key),dtype=t.uint8)
        pair=[t.empty_like(v)for _ in range(2)]
        dist.all_gather(pair,v)
        assert t.equal(pair[0],pair[1])
        digests.append(hashlib.sha256(key).hexdigest()[:12])
        if bits==7 and n>90:assert not t.equal(p,out)
        eng.finish()
        cg.replay()
        assert t.equal(out,p) and t.equal(eng.op.p.cpu(),eng.op.origin[0]) and t.equal(eng.op.c.cpu(),eng.op.origin[1])
        assert all(t.equal(v.cpu(),old) for v,old in zip((eng.op.D,eng.op.I,eng.op.J,eng.op.N,eng.op.T,eng.op.G),eng.op.inner_origin))
        if not rank:
            r0=accept(folder,[97]*(max(n-2,0)*4+1),'stop')
            if j>=10:
                assert r0['queued']
                r0=accept(folder,[97]*(max(n-2,0)*4+1),'stop',drain=True)
            assert r0['source']==source and r0['trained_windows']==max(0,n-2),r0
            assert r0['publishes']==max(0,n//32-1),r0
            print('pass',j,digests[-1],n,r0['publish_ms'],flush=True)
        dist.barrier()
    assert digests[6]==digests[7]
def child(rank,directory):
    t.set_num_threads(1)
    t.cuda.set_device(rank)
    t.manual_seed(2207)
    root=Path(directory)
    runtime.protocol.auth.KEY=root/'temp.key'
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method='file://'+str(root/'comm'))
    try:
        conv=p13.pack(get('layers.4.mlp_conv.kernel_projection.weight').half().cuda())
        model=NS(candidate_selector=NS(hidden_projection=NS(weight=get('candidate_selector.hidden_projection.weight').half().cuda())),
                 layers=[NS(post_attention_layernorm=NS(weight=get('layers.4.post_attention_layernorm.weight').half().cuda()),
                            attention_conv=NS(base_kernel=get('layers.4.attention_conv.base_kernel').half().cuda()),mlp_conv=NS(kernel_projection=NS(weight=conv),base_kernel=get('layers.4.mlp_conv.base_kernel').half().cuda()))])
        with t.inference_mode():eng=runtime.Engine(model,dist.group.WORLD)
        eng.w=conv
        r=t.cuda.Stream()
        r.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(r):run(eng,root,r,rank)
        if eng.pool:eng.pool.shutdown()
    finally:dist.destroy_process_group()
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='lab22-') as td:
        (Path(td)/'temp.key').write_bytes(secrets.token_bytes(32))
        t.multiprocessing.spawn(child,args=(td,),nprocs=2)
    print('TP PASSED',flush=True)
