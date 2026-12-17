"""Replay both reference and deployed candidates in one graph with changing inputs.
Tests require the existing gate. Nothing is installed or loaded from the serving model.
"""
from pathlib import Path
import tempfile,hashlib,os,sys,inspect,subprocess,csv,math,textwrap,json
import bench
D=bench.D
def run(ref,variant=22,rope_mode=5):
    import torch,datt12,rope12
    from types import SimpleNamespace
    torch.ops.load_library(str(bench.V.parents[2]/'_C_stable_libtorch.abi3.so'))
    ops=torch.ops._C
    assert torch.cuda.device_count()==2
    src=inspect.getsource(bench.run)
    decl=textwrap.dedent(src[src.index('    class Item:'):src.index('    rows=[];times=[]')])
    tools=locals().copy();tools.update(PAGES=2304,i32=torch.int32,dt32=torch.float32,dt16=torch.float16,math=math)
    exec(decl,tools)
    Item=tools['Item']
    datt12.candidate=variant
    rope12.mode=rope_mode
    extent=[(n,j) for n in (131072,262144,524288) for j in range(16)]
    positions=[n+i for n,i in extent]
    positions.extend([n+i for n in (1152,2048,2304,4608,2304*113,2304*227) for i in range(-16,17)])
    positions.extend(range(0,104))
    positions.extend([n*2304+v for n in range(8,234) for v in (0,-1,96)])
    positions.extend([n+i for n in (2048,2304,131072,262144,524288) for i in range(-16,17) for _ in range(9)])
    forced=len(positions)-5*33*9
    def qsize(j,n):
        return min(8,n) if j<forced and j%5 else min((j if j<forced else j-forced)%9,n)
    report=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(185+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            x=Item(7,256,1024)
            # Actual engine shape and pitch from the graph-capture log.
            kv=torch.empty_strided((284,2304,1,256),(6635520,256,256,1),device='cuda',dtype=torch.float16)
            x.k=kv[...,:128];x.v=kv[...,128:]
            x.k.normal_();x.v.normal_()
            qkv=vals(8,1280);qw=vals(128);kw=vals(128)
            pos=torch.arange(131072,131080,device='cuda',dtype=torch.int64)
            table=vals(546816,128).clamp_(-1.,1.)
            model=SimpleNamespace(q_size=1024,kv_size=128,head_dim=128,
                q_norm=SimpleNamespace(weight=qw,variance_epsilon=1.e-6),
                k_norm=SimpleNamespace(weight=kw,variance_epsilon=1.e-6),
                rotary_emb=SimpleNamespace(cos_sin_cache=table,rotary_dim=128,is_neox_style=True,use_flashinfer=False))
            # Output sentinels detect writes outside the public mask even after
            # replaying an unrelated context immediately before a short one.
            sentinel=37.
            def compare():
                for buf in x.ref+x.alt:buf.fill_(sentinel)
                native_k=torch.empty((8,128),device='cuda',dtype=torch.float16)
                ops.rms_norm(x.q,qkv[:,:1024].view(8,8,128),qw,1.e-6)
                ops.rms_norm(native_k.view(8,1,128),qkv[:,1024:1152].view(8,1,128),kw,1.e-6)
                ops.rotary_embedding(pos,x.q.view(8,1024),native_k,128,table,True)
                x.call(-1)
                q,k=rope12.apply(model,pos,qkv)
                newq=q.view(8,8,128)
                o,m,s,y=x.alt
                assert datt12.apply(newq,x.k,x.v,x.table,x.lens,x.starts,o,m,s,x.gain)
                ref.reduce_segments[(8,8)](y,o,m,s,x.lens,1,8,1.,y.stride(0),y.stride(1),
                                x.table.stride(0),16,128,128,x.starts,2,16,False,ACTIVE_WINDOW_SIZE=2048)
                outcomes=[]
                for a,b in [(x.q,newq),(native_k,k),*zip(x.ref,x.alt)]:
                    dtype=torch.int16 if a.dtype==torch.float16 else torch.int32
                    outcomes.append((a.view(dtype)!=b.view(dtype)).sum())
                return torch.stack(outcomes)
            for _ in range(3):compare()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):errors=compare()
            scores=torch.empty((len(positions),6),device='cuda',dtype=torch.int64)
            for j,n in enumerate(positions):
                n_q=qsize(j,n)
                x.bind(n,n_q)
                # Reuse no assumptions about an address-stable page table.
                x.table.random_(0,284)
                pos.copy_(torch.arange(8,device='cuda',dtype=torch.int64)+max(0,n-n_q))
                if j%11==0:qw.normal_();kw.normal_()
                qkv.normal_();qkv.mul_(2**((j%18)-12))
                if j%31==0:qkv.zero_()
                if j%37==0:qkv.fill_(1.)
                if j%17==0:x.k.normal_();x.v.normal_()
                if j%19==0:x.k.mul_(4.)
                if j%47==0:
                    # Include maximal page id and a discontinuity at the last page boundary.
                    x.table[:,1::2].fill_(283);x.table[:,::2].fill_(0)
                graph.replay();scores[j].copy_(errors)
            cpu=scores.cpu().tolist()
            for j,out in enumerate(cpu):
                report.append(dict(gpu=rank+3,index=j,seq=positions[j],qsize=qsize(j,positions[j]),
                                  q=out[0],k=out[1],partial=out[2],mx=out[3],denominator=out[4],f16=out[5]))
            total=scores.sum(dim=0).tolist()
            print('stress-bitdiff',rank,len(cpu),total,'first',next(((j,x) for j,x in enumerate(cpu) if sum(x)),None),flush=True)
            bench.csvsave(D/'stress.csv',report)
            assert not any(total),total
            del model,graph,table,x,kv
    keys=['stress.py','bench.py','datt12.py','libdatt12.so','rope12.py','librope12.so','stress.csv']
    (D/'stress-sha.json').write_text(json.dumps({s:hashlib.sha256((D/s).read_bytes()).hexdigest() for s in keys},indent=2)+'\n')
if __name__=='__main__':
    os.umask(0o077)
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
        os.environ.update(TRITON_CACHE_DIR=td,CUDA_CACHE_PATH=td,TMPDIR=td)
        run(bench.module(Path(td),bench.source()))
