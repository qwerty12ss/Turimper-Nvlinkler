"""Recompute both partitions, FP16 + FP32 accumulation on one spare GPU."""
import sys,os,time
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES'].split(',')==['GPU-PAIR-B0','GPU-PAIR-B1']
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,matrix,np
import torch as t
t.set_num_threads(1)
assert t.cuda.get_device_capability()==(7,5)
t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
tmp=Path(Path('root').read_text().strip())
assert tmp.name.startswith('d2cost.') and tmp.parent==Path('/dev/shm')
start=time.monotonic()
def weight(name='lm_head.weight'):
    w=t.from_numpy(np.array(matrix(name),copy=True)).view(t.bfloat16)
    return w.float().half().cuda()
W=weight()
pred,succ,proj=[weight('candidate_selector.'+k)for k in ('predecessor_codebook','successor_codebook','hidden_projection.weight')]
def to(a):
    return t.from_numpy(np.ascontiguousarray(a)).cuda()
def execute(d):
    def arr(key):return np.load(tmp/d.name/(key+'.npy'))
    fixed=to(np.concatenate([arr('fixed'+k) for k in '01'])).long()
    swap=to(np.column_stack([arr('swap'+k) for k in '01'])).long()
    assert len(fixed)==48128 and swap.shape==(d.n,1024)
    tab=W[fixed]
    hid,anchor=to(d.m['hidden']),to(d.m['ids'][:,0]).long()
    n=int(d.mask.sum())
    assert d.mask[:n].all() and not d.mask[n:].any()
    assert hid.dtype==t.float16
    def corr(tag):
        snap=np.load(tmp/f'{d.name}-{tag}.npz')
        a,b=to(snap['A']),to(snap['B'])
        assert a.size(0)==(n+31)//32
        assert t.count_nonzero(b[0])==0
        hp=t.nn.functional.pad(hid[:n],(0,0,0,0,0,len(a)*32-n)).view(len(a),224,-1)
        return t.bmm(t.bmm(hp,a),b).view(-1,7,b.shape[-1])[:n]
    c8,c32,e8,e32=map(corr,['head8','head32','edge8','edge32'])
    # Fixed order. Reference and four head arms share the same matrix multiplication.
    tags=['ref','head8','head32','head8small','head32small','edge8','edge32','edge8small','edge32small']
    raw=np.empty((len(tags),n,2016),np.int32)
    for begin in range(0,n,64):
        sl=slice(begin,min(begin+64,n))
        h=hid[sl]
        batch=len(h)
        sw=swap[sl]
        x=t.stack([h,h+c8[sl],h+c32[sl],h+.25*c8[sl],h+.25*c32[sl]],1).view(batch,35,2048)
        f,ii=(x@tab.T).topk(16)
        dy=t.bmm(x,W[sw].transpose(1,2))
        u,ii2=t.cat([f,dy],2).topk(16)
        ids=t.cat([fixed[ii],sw[:,None,:].expand(-1,35,-1)],2).gather(-1,ii2)
        ids=ids.view(batch,5,7,16)
        u=u.view(batch,5,7,16).float()
        g=h@proj.T
        tr=t.stack([g,g+e8[sl],g+e32[sl],g+.25*e8[sl],g+.25*e32[sl]],1)
        g=t.cat([g[:,None].expand(-1,4,-1,-1),tr],1)
        ids=t.cat([ids,ids[:,:1].expand(-1,4,-1,-1)],1)
        u=t.cat([u,u[:,:1].expand(-1,4,-1,-1)],1)
        parents=t.cat([anchor[sl,None,None,None].expand(-1,9,1,16),ids[:,:,:-1]],2)
        # Match sharded computation, round products in half, add partial edges in FP32.
        p=(pred[parents]*g.unsqueeze(-2)).reshape(-1,16,256).float()
        s=succ[ids].reshape(-1,16,256).float().transpose(1,2)
        edges=(t.bmm(p[:,:,:128],s[:,:128])+t.bmm(p[:,:,128:],s[:,128:])).view(batch,9,7,16,16)
        scores=edges+u.unsqueeze(-2)
        r=t.cat([ids.int().flatten(2),scores.view(t.int32).flatten(2),u.view(t.int32).flatten(2)],2)
        raw[:,sl]=r.transpose(0,1).cpu().numpy()
    assert np.isfinite(raw[:,:,112:].view('f')).all()
    assert (raw[:,:min(32,n)]==raw[:1,:min(32,n)]).all()
    np.save(tmp/(d.name+'-replay.npy'),raw)
    print(d.name,n,round(time.monotonic()-start,2),flush=True)
for d in samples(['test','hold','train']):
    if d.name!='ledger':execute(d)
