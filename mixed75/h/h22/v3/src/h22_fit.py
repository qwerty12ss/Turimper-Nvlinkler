"""Two independent optimizers for DFlash2. CPU tensors only, no autograd in serving."""
import os, math, time, struct, json, hashlib
from pathlib import Path
import numpy as np
import torch

from h22_inner import earlier,SCALE,ATTN,GATE,EARLY,DYN,INPUT,FIRST,DEEP,internal,pack13
DIM=2048
RANK=8
PACK=32
PR=1
CONV=2
DOWN=4
V=248320
# uint8 staging, explicitly packed. A packet is bounded even when all windows are full.
ROW=np.dtype([
    ('n','<i4'),('anchor','<i4'),('path','<i4',(8,)),('gold','<i4',(8,)),('stamp','<i4'),('pad','<i4'),
    ('ids','<i4',(7,16)),('unary','<f4',(7,16)),('h','<f2',(7,DIM)),
    ('teacher','<f2',(8,DIM)),('y','<f2',(8,DIM)),('coef','<f2',(8,2,128)),('state','<f4',(8,DIM)),('x','<f2',(8,DIM)),('pre','<f2',(8,2,128)),('r','<i2',(8,DIM)),('attention','<f2',(8,DIM))])
assert ROW.itemsize%16==0
SHAPES={'P':(256,DIM),'C':(2,DIM),'A':(DIM,RANK),'B':(RANK,DIM)}
BITS={'P':PR,'C':CONV,'A':DOWN,'B':DOWN}
LR={'P':4e-5,'C':.0003,'A':.00012,'B':.00025}
BOUND={'P':.012,'C':.04,'A':.02,'B':.02}

SHAPES.update(D=(256,DIM),I=(2,DIM),J=(256,DIM))
BITS.update(D=DYN,I=INPUT,J=FIRST)
LR.update(D=2e-5,I=3e-4,J=2e-5)
BOUND.update(D=.002,I=.02,J=.002)
SHAPES.update(N=(DIM,),T=(2,DIM),G=(2,6144))
BITS.update(N=SCALE,T=ATTN,G=GATE)
LR.update(N=.00025,T=.0003,G=.0005)
BOUND.update(N=.015,T=.02,G=.03)
def location(name):
    base=Path.home()/'.local/share/ai-models'
    if name=='lm_head.weight':
        p=base/'Qwen4-35B-A3B-FP8'
        return p/json.loads((p/'model.safetensors.index.json').read_text())['weight_map'][name]
    return base/'Qwen4-35B-A3B-Dflash2/model.safetensors'

def raw_weight(name):
    path=location(name)
    with path.open('rb') as f:
        n,=struct.unpack('<Q',f.read(8))
        hdr=json.loads(f.read(n))[name]
    assert hdr['dtype']=='BF16'
    return np.memmap(path,mode='r',dtype='<u2',offset=n+8+hdr['data_offsets'][0],shape=tuple(hdr['shape']))

def to_fp32(rows):
    # BF16 checkpoint bytes -> the FP16 values actually used on SM75 -> FP32.
    return torch.from_numpy(np.ascontiguousarray(rows)).view(torch.bfloat16).float().half().float()

def get(name):
    return to_fp32(np.array(raw_weight(name),copy=True))

class Frozen:
    def __init__(self):
        self.p=get('candidate_selector.hidden_projection.weight')
        self.c=get('layers.4.mlp_conv.base_kernel')[1].contiguous()
        self.i=get('layers.4.mlp_conv.base_kernel')[0].contiguous()
        self.j,self.d=get('layers.4.mlp_conv.kernel_projection.weight').chunk(2)
        self.n=get('layers.4.post_attention_layernorm.weight')
        self.t=get('layers.4.attention_conv.base_kernel')[1].contiguous()
        self.norm=get('norm.weight')
        self.pre=get('candidate_selector.predecessor_codebook')
        self.post=get('candidate_selector.successor_codebook')
        self.head=raw_weight('lm_head.weight')
        assert self.p.shape==(256,DIM) and self.c.shape==(2,DIM) and self.norm.shape==(DIM,)
        assert self.pre.shape==self.post.shape==(V,256) and self.head.shape==(V,DIM)
    def need_mlp(self):
        if not hasattr(self,'gate'):
            self.gate=get('layers.4.mlp.gate_proj.weight')
            self.up=get('layers.4.mlp.up_proj.weight')
            self.down=get('layers.4.mlp.down_proj.weight')
    def rows(self,ids):
        distinct,inv=np.unique(ids.numpy(),return_inverse=True)
        return to_fp32(self.head[distinct])[torch.from_numpy(inv.reshape(tuple(ids.shape)))]

def soft(logits,temp=1.):
    return (logits/temp).softmax(-1)

def dot_rows(w,x):
    return torch.bmm(w,x.unsqueeze(-1)).squeeze(-1)
def mix_rows(q,w):
    return torch.bmm(q[:,None],w).squeeze(1)
def select_rows(n):
    return np.where(np.arange(7)[None,:]<n[:,None])
def fields(data):
    n=data['n']
    if (n<1).any() or (n>8).any() or not (data['stamp']==2207).all():raise ValueError('incomplete K7 window')
    i,j=select_rows(n)
    path=data['path'][i,j]
    if (path<0).any() or (path>=8).any():raise ValueError('invalid walk')
    ids=data['ids'][i,j]
    gold=data['gold'][i,j]
    parent=np.where(j>0,data['gold'][i,np.maximum(0,j-1)],data['anchor'][i])
    for a in (ids,gold,parent):
        if a.min()<0 or a.max()>=V:raise ValueError('invalid token')
    hit=ids==gold[:,None]
    avail=hit.any(1)&((j==0)|(data['ids'][i,np.maximum(0,j-1)]==parent[:,None]).any(1))
    return i,j,path,ids,gold,parent,hit,avail

def backnorm(s,norm,grad):
    inv=torch.rsqrt(s.square().mean(-1,keepdim=True)+1e-6)
    u=s*inv
    g=grad*norm
    return (g-u*(u*g).mean(-1,keepdim=True))*inv

def backblock(u,a,b,co,base,gs,active):
    """u is restored MLP output in residual units. No gradient crosses a window."""
    out={}
    x=u.reshape(-1,DIM)
    if active&DOWN:
        z=(x@a)/math.sqrt(a.shape[1])
        y=(x+z@b).reshape_as(u)
    else:y=u
    if active&CONV:
        out['C']=torch.stack([(gs*y).sum((0,1)),(gs[:,1:]*y[:,:-1]).sum((0,1))])
    if active&DOWN:
        coeff=co.repeat_interleave(16,-1)+base
        dy=gs*coeff[:,:,0]
        dy[:,:-1]+=gs[:,1:]*coeff[:,1:,1]
        dy=dy.reshape(-1,DIM)
        out['B']=z.T@dy
        out['A']=x.T@(dy@b.T)/math.sqrt(a.shape[1])
    return out

def as_cpu(x):
    return torch.from_numpy(np.require(x,requirements=['C','W'])).float()

def new_a():
    return torch.randn((DIM,RANK),generator=torch.Generator().manual_seed(2207),device='cpu')/math.sqrt(DIM)

class Learner:
    def __init__(self,frozen,bits,rate=1.,loss='soft',initial=None):
        if not (1<=bits<=511 and rate in (.25,.5,1.,2.,4.) and loss in ('soft','hard','hidden','hybrid','edge','rank','gap')):
            raise ValueError('invalid optimizer')
        self.f=frozen
        self.bits=bits
        self.rate=rate
        self.loss=loss
        self.baseline={'P':frozen.p,'C':frozen.c,'A':new_a(),'B':torch.zeros(RANK,DIM)}
        self.baseline.update(D=frozen.d,J=frozen.j,I=frozen.i)
        self.baseline.update(N=frozen.n,T=frozen.t,G=torch.ones(2,6144))
        self.early_error=0.
        if bits&(FIRST|INPUT|EARLY):frozen.need_mlp()
        self.names=[k for k in SHAPES if bits&BITS[k]]
        self.p={k:self.baseline[k].clone() for k in self.names}
        self.m={k:torch.zeros_like(x) for k,x in self.p.items()}
        self.v={k:torch.zeros_like(x) for k,x in self.p.items()}
        self.t={k:0 for k in self.names}
        self.rows=0
        self.used=0
        self.best=0
        self.pos=0
        self.error=0.
        self.packets=0
        self.times=[]
        if initial is not None:self.load(initial)
    def wire(self):
        return torch.cat([(pack13(self.p[k]) if k in ('D','J') else self.p[k].half()).reshape(-1) for k in self.names]).contiguous()
    def state(self):
        # Plain arrays only, no pickle, no residuals, IDs or training examples.
        return {k:np.stack([p.numpy(),self.m[k].numpy(),self.v[k].numpy()]) for k,p in self.p.items()}|{'steps':np.array([self.t[k] for k in self.names],dtype='<i8')}
    def load(self,z):
        if set(z)!=set(self.names)|{'steps'} or z['steps'].shape!=(len(self.names),) or z['steps'].dtype!=np.int64:
            raise ValueError('optimizer schema')
        for k,it in zip(self.names,z['steps']):
            v=z[k]
            if not (v.shape==(3,*SHAPES[k]) and v.dtype==np.float32 and 0<=it<=2**45 and np.isfinite(v).all() and (v[2]>=0).all() and np.abs(v[1:]).max()<1e12):
                raise ValueError('invalid optimizer state')
            x=torch.from_numpy(v)
            if (x[0]-self.baseline[k]).abs().max()>BOUND[k]+1.e-6:raise ValueError('invalid optimizer bound')
            self.p[k].copy_(x[0]);self.m[k].copy_(x[1]);self.v[k].copy_(x[2]);self.t[k]=int(it)
    def step(self,grad):
        for k,g in grad.items():
            if not torch.isfinite(g).all():raise ValueError('nonfinite gradient')
            self.t[k]+=1
            it=self.t[k]
            m,v=self.m[k],self.v[k]
            m.lerp_(g,.1)
            v.mul_(.99).addcmul_(g,g,value=.01)
            rate=LR[k]*self.rate*math.sqrt(1-.99**it)/(1-.9**it)
            delta=self.p[k].addcdiv(m,v.sqrt().add_(1e-8),value=-rate)-self.baseline[k]
            self.p[k].copy_(self.baseline[k]+delta.clamp_(-BOUND[k],BOUND[k]))
    @torch.no_grad()
    def fit(self,d):
        if len(d)==0:return
        start=time.perf_counter()
        i,j,idx,ids,gold,prev,hit,mask=fields(d)
        f=self.f
        h=as_cpu(d['h'][i,j])
        n=len(i)
        grads={}
        if self.bits&PR and mask.any():
            kk=np.flatnonzero(mask)
            c=f.pre[prev[kk],None]*f.post[ids[kk]]
            hk=h[kk]
            score=as_cpu(d['unary'][i[kk],j[kk]])+dot_rows(c,hk@self.p['P'].T)
            q=soft(score)
            q[torch.arange(len(kk)),torch.from_numpy(hit[kk].argmax(1))]-=1
            grads['P']=mix_rows(q,c).T@hk/len(kk)
        if self.bits&DEEP:
            truth=as_cpu(d['teacher'][i,idx])
            if not torch.isfinite(truth).all():raise ValueError('invalid TP teacher')
            if self.loss!='hidden':
                labels=np.column_stack([ids,gold])
                w=f.rows(torch.from_numpy(labels))
                ref=dot_rows(w,truth)
                est=dot_rows(w,h)
                top=hit.any(1)
                ref[top,-1]=-1e5
                est[top,-1]=-1e5
                right=torch.from_numpy(np.where(top,hit.argmax(1),16))
                self.best+=int((ref.argmax(1)==right).sum())
                self.pos+=n
                target=torch.zeros_like(ref)
                target.scatter_(1,right[:,None],1.)
                if self.loss not in ('hard','rank','gap'):target.lerp_(soft(ref),.8)
                if self.loss in ('edge','rank','gap'):
                    proj=self.p.get('P',f.p)
                    edges=f.pre[prev,None]*f.post[labels]
                    pred=est+dot_rows(edges,h@proj.T)
                    err=soft(pred)-target
                    if self.loss=='gap':
                        best=pred.gather(1,right[:,None])
                        rival=pred.scatter(1,right[:,None],-1e5).max(1,keepdim=True).values
                        err*=((best-rival)<2)*torch.from_numpy(np.where(j<2,1.,.5).astype('f'))[:,None]
                    gh=mix_rows(err,w)+mix_rows(err,edges)@proj
                else:gh=mix_rows(soft(est)-target,w)
            if self.loss in ('hidden','hybrid'):
                dh=torch.nn.functional.normalize(h,dim=1)-torch.nn.functional.normalize(truth,dim=1)
                gh=dh if self.loss=='hidden' else gh+.2*dh
            s=as_cpu(d['state'][i,j+1])
            approx=s*torch.rsqrt(s.square().mean(1,keepdim=True)+1.e-6)*f.norm
            err=float(torch.linalg.vector_norm(approx-h)/torch.linalg.vector_norm(h).clamp(min=1e-6))
            self.error=max(self.error,err)
            if not err<.025:raise ValueError(('norm alignment',err))
            gs=torch.zeros((len(d),8,DIM))
            gs[i,j+1]=backnorm(s,f.norm,gh)/n
            grads.update(backblock(as_cpu(d['y'])*256,self.p.get('A'),self.p.get('B'),as_cpu(d['coef']),self.p.get('C',f.c),gs,self.bits))
            if self.bits&EARLY:
                res=attn=None
                if self.bits&(SCALE|ATTN):
                    res=torch.from_numpy(np.require(d['r'],requirements=['C','W'])).view(torch.bfloat16).float()
                    attn=as_cpu(d['attention'])*256
                    # Check using base norm plus bounded update tolerance. N may be stale within a packet.
                    xraw=as_cpu(d['x'])
                    est=res*torch.rsqrt(res.square().mean(-1,keepdim=True)+1e-6)*f.n
                    err=float((est-xraw).norm()/xraw.norm().clamp(min=1e-6))
                    if not err<.1:raise ValueError(('attention alignment',err))
                    self.early_error=max(self.early_error,err)
                grads.update(earlier(gs,as_cpu(d['y'])*256,as_cpu(d['x']),as_cpu(d['pre']),as_cpu(d['coef']),
                    res,attn,f,self.p,self.bits,step=16,turn=next(self.t[k] for k in ('N','T','G') if k in self.t)))
                if self.bits&DYN:
                    grads.update(internal(gs,as_cpu(d['y'])*256,as_cpu(d['x']),None,None,None,None,f,DYN,
                        self.p.get('A'),self.p.get('B')))
            elif self.bits&(DYN|INPUT|FIRST):
                grads.update(internal(gs,as_cpu(d['y'])*256,as_cpu(d['x']),as_cpu(d['pre']),as_cpu(d['coef']),
                    self.p.get('I',f.i),self.p.get('C',f.c),f,self.bits,self.p.get('A'),self.p.get('B'),
                    step=16,turn=self.t.get('I',self.t.get('J',0))))
        self.step(grads)
        self.rows+=n;self.used+=int(mask.sum());self.packets+=1
        self.times.append(1000*(time.perf_counter()-start))
    def info(self):
        return dict(early_error=self.early_error,modified={k:int((pack13(self.p[k])!=self.baseline[k]).sum()) for k in self.names if k in ('D','J')},rows=self.rows,available=self.used,packets=self.packets,steps=self.t.copy(),teacher_hits=self.best,teacher_rows=self.pos,norm_err=self.error,
            ms=[round(float(t),4) for t in np.percentile(self.times,[50,95,100])] if self.times else [],cpu_ms=round(sum(self.times),3),
            rms={k:round((v-self.baseline[k]).square().mean().sqrt().item(),8) for k,v in self.p.items()})
