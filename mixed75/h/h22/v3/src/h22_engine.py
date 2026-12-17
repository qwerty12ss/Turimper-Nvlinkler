"""One private sequence, TP2, K=7. No changes to target parameters or verifier."""
import os,time,hashlib,traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch as t
import torch.distributed as dist
import h22_protocol as protocol
from h22_fit import Frozen,Learner,PACK,ROW
from h22_ops import Hooks,Ring,msize

def cpu_only():
    # Keep background work on a single logical CPU on the server. No CPU affinity changes to inference.
    try:os.sched_setaffinity(0,{11})
    except (PermissionError,OSError):pass

class Work:
    def __init__(self,f,cfg,root,bank):
        self.cfg=cfg
        self.root=root
        self.bank=bank
        self.source,initial=bank.start(cfg)
        self.model=Learner(f,cfg['bits'],cfg['rate'],cfg['loss'],initial)
        self.ids=[]
        self.failure=None
        self.ready={}
        self.sig=None
        self.seen=0
        self.log=[]
        self.last=0
    @t.inference_mode()
    def consume(self,host,events,n,width,seq,publish):
        if self.failure:return
        try:
            for e in events:e.synchronize()
            with t.device('cpu'):
                data=np.ndarray((n,),dtype=ROW,buffer=host.numpy(),strides=(width,))
                for row in data:
                    anchor=int(row['anchor'])
                    if not self.ids:self.ids.append(anchor)
                    if anchor!=self.ids[-1]:raise ValueError(('anchor offset',self.seen))
                    self.ids.extend(int(x) for x in row['gold'][:int(row['n'])])
                    self.seen+=1
                if self.cfg['sample']:
                    # Explicit trace mode on a private laboratory task, never an implicit session log.
                    if not (width==ROW.itemsize or width==ROW.fields['r'][1] and self.cfg['bits']==56):
                        raise ValueError('unexpected activation layout')
                    # Preserve the exact V2 trace layout when N/T are disabled.
                    with (self.root/'activation.bin').open('ab') as fp:host.numpy()[:n*width].tofile(fp)
                self.model.fit(data)
                if publish:self.ready[seq]=self.model.wire()
        except Exception as e:
            self.failure=repr(e)
            traceback.print_exc()
    @t.inference_mode()
    def finish(self,metrics):
        try:
            with t.device('cpu'):
                if self.failure:raise RuntimeError(self.failure)
                r=dict(self.model.info(),**metrics,source=self.source,trained_windows=self.seen,tokens=len(self.ids),
                       prefix=protocol.sha(self.ids),ticket=self.cfg['ticket'])
                if self.cfg['scope']!='single':
                    self.bank.pending=(self.root,self.cfg,r,self.model.state())
                protocol.send(self.root,'result',r)
                self.ids.clear()
        except Exception as e:
            traceback.print_exc()
            protocol.send(self.root,'result',dict(failure=repr(e)))
    def get(self,seq):
        for k in list(self.ready):
            if k<seq:self.ready.pop(k)
        return self.ready.pop(seq,None)

class Engine:
    def __init__(self,model,group=None):
        if group is None:
            from vllm.distributed.parallel_state import get_tp_group
            group=get_tp_group().cpu_group
        self.tp=group
        self.rank=dist.get_rank(self.tp)
        assert dist.get_world_size(self.tp)==2
        self.op=Hooks(self.rank==0)
        self.op.weights(model.candidate_selector.hidden_projection.weight,model.layers[-1].mlp_conv.base_kernel[1])
        mlp=model.layers[-1].mlp_conv
        self.op.inner(mlp.base_kernel[0],mlp.kernel_projection.weight)
        block=model.layers[-1]
        self.op.early(block.post_attention_layernorm.weight,block.attention_conv.base_kernel[1],self.rank)
        self.teacher=None
        self.cfg=None
        self.task=None
        self.pool=None
        if not self.rank:
            self.ring=Ring(self.op)
            self.pool=ThreadPoolExecutor(1,initializer=cpu_only,thread_name_prefix='d2fit')
            self.bank=protocol.Store(capacity=16)
            self.buf=[t.empty(PACK*ROW.itemsize,dtype=t.uint8,pin_memory=True,device='cpu') for _ in range(4)]
            self.tasks=[None]*len(self.buf)
            self.frozen=None
            self.fin=None
        print('H22 wired',self.rank,flush=True)
    def broadcast(self,payload,bits):
        if self.rank:
            payload=t.empty(msize(bits),dtype=t.float16,device='cpu')
        assert payload.dtype==t.half and payload.is_contiguous() and payload.numel()==msize(bits)
        dist.broadcast(payload.view(t.uint8),0,group=self.tp)
        self.op.install(bits,payload)
    def handshake(self,code):
        signal=t.tensor([code],dtype=t.int32,device='cpu')
        dist.broadcast(signal,0,group=self.tp)
        return signal.item()
    def start(self,path,nonce):
        assert self.cfg is None
        cfg=protocol.fetch(path,nonce)
        if cfg is None:return
        self.cfg=cfg
        self.teacher=None
        self.n=self.updates=self.skips=self.waited=0
        self.pub_ms=0.
        self.bits=cfg['bits']
        self.period=cfg['period']
        self.events=[]
        self.pending=None
        self.awaiting=True
        if not self.rank:
            self.ring.reset(self.bits)
            # The worker may finish the previous optimizer during prefill. Create
            # model tensors on the TP thread, matching the proven synchronous path.
            self.current_path=path
        if not cfg.get('defer'):self.activate()
    @t.inference_mode()
    def setup_cpu(self,cfg,path,fin):
        # Collect the previous optimizer before installing the next model.
        if fin is not None:fin.result(timeout=30)
        self.bank.flush()
        with t.device('cpu'):
            if self.frozen is None:
                print('H22 CPU initialize',flush=True)
                self.frozen=Frozen()
                self.frozen.need_mlp()
                print('H22 CPU initialized',flush=True)
                if not (t.equal(self.op.origin[0].float(),self.frozen.p) and t.equal(self.op.origin[1].float(),self.frozen.c)):
                    raise ValueError('H22 checkpoint mismatch')
            job=Work(self.frozen,cfg,path,self.bank)
            return job,job.model.wire()
    def activate(self):
        if self.cfg is None or not self.awaiting:return
        tic=time.perf_counter()
        ok=1;wire=None
        if not self.rank:
            try:
                self.job,wire=self.setup_cpu(self.cfg,self.current_path,self.fin)
                self.fin=None
            except Exception:
                traceback.print_exc();ok=-1
        if self.handshake(ok)<0:raise ValueError('H22 incompatible local state')
        self.broadcast(wire,self.bits)
        self.awaiting=False
        self.install_ms=1000*(time.perf_counter()-tic)
        print('H22 active',self.rank,self.bits,self.period,flush=True)
    def add(self,gold,path,count):
        if self.cfg is None:return
        assert not self.awaiting
        k=self.n%PACK
        idx=(self.n//PACK)%len(self.buf) if not self.rank else 0
        if not self.rank:
            if k==0:
                prior=self.tasks[idx]
                if prior and not prior.done():
                    self.waited+=1
                    prior.result(timeout=30)
            self.ring.add(gold,path,count,self.teacher)
            self.teacher=None
            if (k+1)%self.ring.segment==0:self.flush(idx,k+1)
        self.n+=1
        if not self.rank:
            if k==PACK-1:
                assert self.pending is None
                self.pending=(idx,self.events,self.n//PACK)
                self.events=[]
            if k==1 and self.pending:
                a,e,i=self.pending
                self.submit(a,e,PACK,i)
                self.pending=None
        # The state published on both ranks always lags by at least 32 verified windows.
        if self.period and self.n>self.period and (self.n-PACK)%self.period==0:
            self.publish((self.n-PACK)//PACK)
    def flush(self,idx,count):
        begin=(count-self.ring.n)*self.ring.width
        self.events.append(self.ring.flush(self.buf[idx][begin:]))
    def submit(self,idx,ev,n,seq):
        if n<=0:return
        ready=bool(self.period and n==PACK and (seq*PACK)%self.period==0)
        self.tasks[idx]=self.pool.submit(self.job.consume,self.buf[idx],ev,n,self.ring.width,seq,ready)
    def publish(self,version):
        tic=time.perf_counter()
        vals=None
        if not self.rank:
            f=self.tasks[(version-1)%len(self.buf)]
            if self.cfg['det'] or f.done():
                f.result(timeout=30)
                vals=self.job.get(version)
        if self.handshake(int(vals is not None)):
            self.broadcast(vals,self.bits)
            self.updates+=1
        else:self.skips+=1
        self.pub_ms+=1000*(time.perf_counter()-tic)
    def finish(self):
        if self.cfg is None:return
        if self.awaiting:self.activate()
        self.op.restore()
        self.teacher=None
        if not self.rank:
            tail=self.n%PACK
            if self.pending:
                idx,ev,seq=self.pending
                self.submit(idx,ev,PACK-2+tail,seq)
                self.pending=None
            idx=(self.n//PACK)%len(self.buf)
            if self.ring.n:self.flush(idx,tail)
            if tail>2:self.submit(idx,self.events,tail-2,1+self.n//PACK)
            self.fin=self.pool.submit(self.job.finish,dict(windows=self.n,install_ms=round(self.install_ms,4),publishes=self.updates,skips=self.skips,
                wait_slots=self.waited,publish_ms=round(self.pub_ms,4)))
            self.job=None
        print('H22 reset',self.rank,self.n,self.updates,self.skips,flush=True)
        self.cfg=None

engine=None
def setup(model):
    global engine
    assert engine is None
    engine=Engine(model)
    model.layers[-1].h22_last=True
def attention(a,r):
    if engine is not None:engine.op.attention(a,r)
def gating(gu):
    if engine is not None:engine.op.gating(gu)
def pre(x,coeff):
    if engine is not None:engine.op.pre(x,coeff)
def before(x,coeff,scales=None):
    if engine is not None and x.shape==(8,2048):
        return engine.op.down(x,coeff,scales)
    return x
def norm(state,h):
    if engine is not None and h.shape==(8,2048):engine.op.norm(state,h)
def top(ids,u,anchor):
    if engine is not None:engine.op.top(ids,u,anchor)
def teacher(h):
    if engine is not None and engine.cfg is not None and not engine.rank and engine.bits&510:
        engine.teacher=h.contiguous()
def activate():
    if engine is not None:engine.activate()
def start(path,nonce):
    if engine is not None:engine.start(path,nonce)
def add(gold,path,count):
    if engine is not None:engine.add(gold,path,count)
def finish():
    if engine is not None:engine.finish()
