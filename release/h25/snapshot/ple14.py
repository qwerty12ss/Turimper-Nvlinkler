"""Shadow TP2 PLE on real groups of eight inputs. Use only on the private TP2 lab."""
import torch,json
from pathlib import Path
from torch.distributed import _symmetric_memory as sym
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer as PLE
from vllm.distributed.parallel_state import get_tp_group
root=Path(__file__).parent
base=PLE._dequantize_embeddings
handle=None
def begin(cfg,rank):
    global gpu,rec,job,buf,peer,handle,seen
    gpu=rank;rec=[];job=cfg['name'];seen=0
    if handle is None:
        buf=sym.empty((2,8,5120),device=torch.device('cuda',torch.cuda.current_device()),dtype=torch.float16)
        handle=sym.rendezvous(buf,get_tp_group().device_group)
        assert handle.rank==rank
        peer=handle.get_buffer(rank^1,(2,8,5120),buf.dtype)
    PLE._dequantize_embeddings=hook
def hook(self,*args,**kw):
    global seen
    x=base(self,*args,**kw)
    seen+=1
    if seen not in (1,9,26,47,80,107) or x.size(0)<8:return x
    w=self.kv_proj.weight
    if x.ndim!=2 or tuple(w.shape)!=(10240,2048) or x.dtype!=torch.float16 or w.dtype!=x.dtype:
        print('H14 PLE fallback',tuple(w.shape),w.dtype,tuple(x.shape),x.dtype,flush=True)
        return x
    # The prefill sequence can be sharded. Broadcast rank zero's eight rows.
    a=x[:8].contiguous().clone()
    handle.barrier()
    if gpu==0:peer.view(-1)[:a.numel()].copy_(a.view(-1))
    handle.barrier()
    if gpu==1:a.view(-1).copy_(buf.view(-1)[:a.numel()])
    handle.barrier()
    local=buf[gpu]
    out=torch.empty((8,10240),dtype=x.dtype,device=x.device)
    shard=w.narrow(0,gpu*5120,5120)
    def split():
        torch.mm(a,shard.t(),out=local)
        handle.barrier()
        peer[gpu].copy_(local,non_blocking=True)
        handle.barrier()
        torch.cat((buf[0],buf[1]),dim=1,out=out)
    def full():return self.kv_proj(a)[0]
    gold=full()
    split()
    bad=int(torch.count_nonzero(gold.view(torch.int16)!=out.view(torch.int16)))
    diff=(gold.float()-out.float()).abs().max().item()
    times=[[],[]]
    for i in range(12):
        for v in (i%2,1-i%2):
            f=(full,split)[v]
            handle.barrier()
            u,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            u.record()
            for _ in range(12):f()
            e.record()
            e.synchronize()
            times[v].append(round(1e3*u.elapsed_time(e)/12,3))
    rec.append(dict(chunk=seen,bad=bad,maxabs=diff,rank=gpu,times=times))
    print('H14 PLE',gpu,seen,bad,diff,flush=True)
    return x
def finish(r):
    PLE._dequantize_embeddings=base
    (root/('ple14-'+job+'-'+str(gpu)+'.json')).write_text(json.dumps(rec))
    r['ple14']=len(rec)
