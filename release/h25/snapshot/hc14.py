"""TP2 prefill-only experiment. Symmetric storage is distinct from the TP workspace."""
import sys,torch,json
from pathlib import Path
from torch.distributed import _symmetric_memory as sym
from vllm.models.qwen4_exp.nvidia import model as M,hyperconnection as C
from vllm.models.qwen4_exp.nvidia.ops import hc
base_gate=C.hc_gate_mix
base_get=M._prefill_hc_gather
handle=None
root=Path(__file__).parent
def begin(cfg,rank):
    global mode,num,records,job,gpu,pending,handle,dst,remote,main,comm,local
    job=cfg['name'];gpu=rank;records=[]
    mode=cfg.get('hc14',0)
    num=0;pending=False
    if not mode:return
    assert mode in ('check',1,2,4)
    if handle is None:
        group=M.get_tp_group().device_group
        dst=sym.empty((4608,2048),dtype=torch.float16,device=torch.device('cuda',torch.cuda.current_device()))
        handle=sym.rendezvous(dst,group)
        assert handle.rank==rank and handle.world_size==2
        remote=handle.get_buffer(rank^1,(4608,2048),dst.dtype).narrow(0,2304*rank,2304)
        local=dst.narrow(0,2304*rank,2304)
        comm=torch.cuda.Stream()
    C.hc_gate_mix=gate
    M._prefill_hc_gather=gather
def direct(x,g,n):
    main=torch.cuda.current_stream()
    # Protect the previous layer's reads on both ranks before a remote store.
    comm.wait_stream(main)
    with torch.cuda.stream(comm):handle.barrier()
    chunk=2304//n
    for i in range(n):
        start=i*chunk
        ox=local.narrow(0,start,chunk)
        hc._hc_gate_mix_kernel[(chunk,4)](x.narrow(0,start,chunk),g.narrow(0,start,chunk),ox,x.stride(0),g.stride(0),2048,8192,4,512,launch_pdl=False)
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            remote.narrow(0,start,chunk).copy_(ox,non_blocking=True)
    with torch.cuda.stream(comm):handle.barrier()
    main.wait_stream(comm)
    return dst
def gate(x,g,c):
    global num,pending
    if x.shape!=(2304,8192) or c!=4 or x.dtype!=torch.float16 or torch.cuda.is_current_stream_capturing():return base_gate(x,g,c)
    block=sys._getframe(1).f_locals.get('self')
    if '.mlp_hyper_connection.' not in getattr(getattr(block,'input_mix_weight_up',None),'prefix',''):return base_gate(x,g,c)
    assert not pending and g.shape==x.shape and g.dtype==x.dtype and g.stride(1)==x.stride(1)==1
    idx=num;num+=1
    if mode=='check':
        if idx%23:return base_gate(x,g,c)
        # Compare actual local gates and both peer halves. Never forward test data.
        ref=base_get(base_gate(x,g,c))
        rec=dict(step=idx,rank=gpu)
        for rep in range(4):
            stripes=(0,1,2,4)[(rep+idx//23)%4]
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            proposal=direct(x,g,stripes) if stripes else base_get(base_gate(x,g,c))
            b.record()
            same=torch.equal(ref.view(torch.int16),proposal.view(torch.int16))
            b.synchronize()
            rec[str(stripes)]=[round(a.elapsed_time(b)*1000,3),same]
        records.append(rec)
        return base_gate(x,g,c)
    direct(x,g,mode)
    pending=True
    return local
def gather(x):
    global pending
    if not pending:return base_get(x)
    assert x.data_ptr()==local.data_ptr()
    pending=False
    return dst
def finish(rec):
    C.hc_gate_mix=base_gate
    M._prefill_hc_gather=base_get
    assert not pending
    rec['hc14']=[mode,num]
    if records:
        with (root/('hc14-'+job+'-'+str(gpu)+'.json')).open('w') as f:json.dump(records,f)
    if mode:print('H14 HC',gpu,mode,num,len(records),sum(not e[v][1] for v in ['0','1','2','4'] for e in records),flush=True)
