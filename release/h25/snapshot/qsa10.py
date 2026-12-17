"""H10 opt-in adapters. No allocation in the graph-captured TP2 merge."""
import ctypes as C
from pathlib import Path
import torch

P=C.c_void_p
I=C.c_int
lib=C.CDLL(str(Path(__file__).with_name('libqsa10.so')))
lib.pre10.argtypes=[P]*7+[I]*5+[P]
lib.merge10.argtypes=[P]*3+[I,P]
lib.pre10.restype=lib.merge10.restype=I
seen=set()
MODE=0
MIN_WIDTH=16384
JOIN='peerhist'
_link=None

def invoke(q,k,t,v,z,o,m,mode):
    err=lib.pre10(q.data_ptr(),k.data_ptr(),t.data_ptr(),v.data_ptr(),z.data_ptr(),
                  o.data_ptr(),m.data_ptr(),len(q),z.shape[1],k.stride(0),k.shape[1],
                  mode,torch.cuda.current_stream().cuda_stream)
    if err:raise RuntimeError('pre10 failed '+str(err))

_h11_width=0
_h11_audit=None
def try_prefill(q,k,t,v,z,o,m,order):
    global _live_calls
    if _h11_width and z.shape[1]>=_h11_width:
        import h11qsa
        if not h11qsa.compact(q,k,t,v,z,o,m,order):return False
        if not _live_calls:print('H11 QSA11 compact prefill active',torch.cuda.current_device(),len(q),z.shape[1],flush=True)
        _live_calls+=1
        if _h11_audit is not None:h11qsa.audit(m,len(q),_h11_audit)
        return True
    if (not MODE or order!=2 or len(q)%16 or len(q)>4096 or z.shape[1]<MIN_WIDTH or
        z.shape[1]>1048576 or z.shape[1]%64 or q.shape[1:]!=(4,128) or
        q.dtype!=torch.float16 or k.dtype!=q.dtype or k.shape[1]%64 or
        k.stride(1)!=128 or k.stride(-1)!=1 or k.stride(0)%8 or
        t.dtype!=torch.int32 or t.shape[0]!=1 or t.stride(-1)!=1 or
        v.dtype!=torch.int32 or v.numel()!=len(q) or v.stride(0)!=1 or
        o.shape!=(len(q),512) or o.dtype!=torch.int32 or z.dtype!=torch.float32 or
        m.nbytes<len(q)*16 or m.data_ptr()%16 or not all(x.is_contiguous() for x in (q,z,o,m))):
        return False
    mode=(1 if z.shape[1]<49152 else 2) if MODE==3 else MODE
    if mode==1:
        import prefill75
        prefill75.apply(q,k,t,v,z,order)
    invoke(q,k,t,v,z,o,m,mode)
    _live_calls+=1
    if _audit is not None:
        rc=lib.audit10(m.data_ptr(),len(q),_audit.data_ptr(),mode,torch.cuda.current_stream().cuda_stream)
        if rc:raise RuntimeError('audit10 failed '+str(rc))
    if ('prefill',mode) not in seen:
        print("H10 QSA streamed prefill",mode,MIN_WIDTH,flush=True)
        seen.add(('prefill',mode))
    return True

def join(a,b,out,mode):
    assert a.dtype==b.dtype==torch.int64 and out.dtype==torch.int32
    assert a.shape==b.shape==out.shape==(8,512)
    assert a.is_contiguous() and b.is_contiguous() and out.is_contiguous()
    err=lib.merge10(a.data_ptr(),b.data_ptr(),out.data_ptr(),mode,torch.cuda.current_stream().cuda_stream)
    if err:raise RuntimeError('merge10 failed '+str(err))

class SymmetricLink:
    def __init__(self,group):
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as sym
        assert dist.get_world_size(group)==2 and not torch.cuda.is_current_stream_capturing()
        self.rank=dist.get_rank(group)
        self.pair=sym.empty((2,8,512),dtype=torch.int64,device=torch.device('cuda',torch.cuda.current_device()))
        self.buf=self.pair[0]
        self.handle=sym.rendezvous(self.pair,group)
        self.peer=self.handle.get_buffer(self.rank^1,(8,512),torch.int64)
    def merge(self,out,mode):
        # Keep the buffers alive across all graph replays. The second barrier
        # retires remote reads BEFORE the next layer is allowed to reuse them.
        self.handle.barrier(channel=0)
        mark(3)
        join(self.buf,self.peer,out,mode)
        self.handle.barrier(channel=1)

def setup_link():
    global _link
    if TRACE:setup_trace()
    if not JOIN.startswith('peer') or _link is not None:return
    from vllm.distributed.parallel_state import get_tp_group
    _link=SymmetricLink(get_tp_group().device_group)
    global _h11_db
    import h11qsa
    assert JOIN=='peerhist' and not TRACE
    _h11_db=h11qsa.DoubleBuffer(_link.pair,_link.handle,_link.rank,None)
    print("H10 QSA TP2 symmetric buffers",_link.rank,flush=True)

_h11_db=None
_h11_count=-1
def h11_begin():
    global _h11_count
    assert _h11_count==-1 and _h11_db is not None
    _h11_count=0
def h11_end():
    global _h11_count
    assert _h11_count==10,('expected ten ordered S layers',_h11_count)
    _h11_count=-1
    print('H11 QSA9 captured S',_link.rank,'10 publish barriers, 2 slots',flush=True)
def part_tensor(q):
    if _h11_count>=0:
        assert _h11_count<10 and _h11_db.buf.device==q.device
        return _h11_db.local[_h11_count&1]
    if JOIN.startswith('peer'):
        assert _link is not None and _link.buf.device==q.device
        return _link.buf
    return q.new_empty((8,512),dtype=torch.int64)

def merge(tp,part,out):
    global _h11_count
    if _h11_count>=0:
        slot=_h11_count&1
        assert tp.rank_in_group==_h11_db.rank and _h11_db.local[slot] is part
        _h11_db.handle.barrier(channel=slot)
        join(part,_h11_db.peer[slot],out,1)
        _h11_count+=1
        return
    if JOIN.startswith('peer'):
        assert _link is not None and part is _link.buf
        _link.merge(out,int(JOIN=='peerhist'))
    else:
        gathered=tp.all_gather(part,dim=0)
        mark(3)
        if JOIN=='hist':
            join(gathered[:8],gathered[8:],out,1)
        elif JOIN=='off':
            import shard75
            shard75.merge(gathered,out)
        else:
            raise RuntimeError(JOIN)
    mark(4)
    if 'join' not in seen:
        print("H10 QSA TP2 merge",JOIN,flush=True)
        seen.add('join')


lib.audit10.argtypes=[P,I,P,I,P]
lib.audit10.restype=I
EXTRA=0
_audit=None
_live_calls=0
def report():
    global _audit,_live_calls,_h11_audit
    if _h11_audit is not None:
        print("H11 QSA11 rows,under,over,bad,prior_replay,compact_replay",torch.cuda.current_device(),_h11_audit.tolist(),flush=True)
        _h11_audit=None
    if _live_calls:
        print("H10 QSA calls",torch.cuda.current_device(),_live_calls,flush=True)
    if _audit is not None:
        print("H10 QSA audited",torch.cuda.current_device(),
              "rows/sum/under/over/bad/replayed",_audit.tolist(),flush=True)
    _audit=None
    _live_calls=0

def configure(arm):
    global MODE,EXTRA,MIN_WIDTH,_audit,_request,_arm
    _arm=arm
    _request+=1
    if TRACE:_trace[0].zero_()
    import json
    report()
    cfg=json.loads(Path(__file__).with_name('qsa10-mode.json').read_text())
    MODE={'off':0,'onepass':1,'stream':2,'adaptive':3}[cfg['prefill']]
    global _h11_width,_h11_audit
    test11=json.loads(Path(__file__).with_name('h11qsa.json').read_text())
    _h11_width=int(test11['min_width'])
    assert not _h11_width or (MODE==0 and 16384<=_h11_width<=1048576)
    if _h11_width and test11.get('audit'):
        _h11_audit=torch.zeros(6,dtype=torch.int64,device='cuda')
    print('H11 QSA11 min width',torch.cuda.current_device(),_h11_width,flush=True)
    EXTRA=int(cfg['extra_rows'])
    MIN_WIDTH=int(cfg['min_width'])
    assert EXTRA in (0,64,128) and 4096<=MIN_WIDTH<=1048576
    for i in (1,2):seen.discard(('prefill',i))
    if cfg.get('audit',False) and MODE:
        _audit=torch.zeros(6,dtype=torch.int64,device='cuda')
    print("H10 QSA setup",torch.cuda.current_device(),arm,JOIN if arm=='S' else 'B-original',cfg,flush=True)


TRACE=False
lib.mark10.argtypes=[P,P,I,I,P]
lib.mark10.restype=I
_trace=None
_request=0
_arm=None
def setup_trace():
    global _trace
    if _trace is not None:return
    assert not torch.cuda.is_current_stream_capturing()
    import d7
    _trace=(torch.zeros(1,dtype=torch.int32,device='cuda'),
            torch.zeros((32768,5),dtype=torch.int64,device='cuda'))
    # Existing draft report is called on both ranks after the request. Avoid
    # editing its file or reading timestamps during a graph replay.
    old=d7.finish
    def after():
        old()
        dump_trace()
    d7.finish=after

def mark(stage):
    if not TRACE:return
    cursor,values=_trace
    code=lib.mark10(cursor.data_ptr(),values.data_ptr(),stage,len(values),
                    torch.cuda.current_stream().cuda_stream)
    if code:raise RuntimeError('mark10 failed '+str(code))

def dump_trace():
    if not TRACE or _arm!='S':return
    import numpy as np
    cursor,values=_trace
    count=int(cursor.item())
    if not count:return
    data=values[:count].cpu().numpy()
    point=Path(__file__).parent
    rank=torch.distributed.get_rank()
    tag=f's{_request:04d}-{JOIN}-r{rank}'
    root=point/'qsa10-trace'
    root.mkdir(exist_ok=True)
    np.save(root/(tag+'.npy'),data,allow_pickle=False)
    print("H10 QSA trace",tag,"calls",count,"saved",len(data),flush=True)

