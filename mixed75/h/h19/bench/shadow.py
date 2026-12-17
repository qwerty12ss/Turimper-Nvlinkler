from pathlib import Path
import sys,os,ctypes as ct
os.environ['CUDA_VISIBLE_DEVICES']=os.environ['RESERVE_UUID']
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,weights,np
import torch
torch.set_num_threads(3)
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5)
F=Path(os.environ['F'])
lib=ct.CDLL(str(F/'src/candidate.so'))
P=ct.c_void_p
I=ct.c_int
stream=torch.cuda.current_stream().cuda_stream
def api(k,args):
    fn=getattr(lib,k);fn.argtypes=args
    def call(*xs):
        err=fn(*xs)
        if err:raise ValueError((k,err))
    return call
reset=api('reset_policy',[P])
setup=api('config10',[I,I,P])
cfg=api('config12',[I])
mode=api('config13',[I])
cfg17=api('config17',[I,P,P])
cfg19=api('config19',[I,P,P,P])
propose=api('propose_tree',[P]*7)
verify=api('walk_tree',[P]*8)
theta=np.load(F/'src/path.npy')
zero=np.zeros(128,'f')
params=np.fromfile(Path(os.environ['R'])/'params.bin','f')
assert np.array_equal(params[60:],np.load(F/'src/all_0_3.npy'))
def gpu(a):return torch.as_tensor(a,device='cuda')
def load(name):return torch.from_numpy(weights(slice(None),name)).to(device='cuda',dtype=torch.half)
W=load('lm_head.weight')
H,A,B=[load('candidate_selector.'+k) for k in ('hidden_projection.weight','predecessor_codebook','successor_codebook')]
def rerank(d):
    h=gpu(d.m['hidden'][:,0])
    base=gpu(d.cand[:,0]).long()
    vals=[];voc=[]
    for rank in [0,1]:
        rd=np.load(d.path/f'r{rank}.npz')
        ids=gpu(np.delete(rd['initial'],rd['slots'])).long()+rank*124160
        updates=gpu(rd['swap']).long()+rank*124160
        v,idx=(h@W[ids].T).topk(40)
        qs=[torch.bmm(h[i:i+64,None],W[updates[i:i+64]].transpose(1,2)).squeeze(1)for i in range(0,d.n,64)]
        vals.extend([v,torch.cat(qs)]);voc.extend([ids[idx],updates])
    val=torch.cat(vals,1);allids=torch.cat(voc,1)
    val[(allids[:,:,None]==base[:,None,:]).any(-1)]=-float('inf')
    vx,ix=val.topk(16)
    ids=torch.cat([base,allids.gather(1,ix)],1)
    unary=torch.cat([gpu(d.m['unary'][:,0]),vx.float()],1)
    z=gpu(d.m['hidden'][:,:2])@H.T
    pg=A[gpu(d.m['ids'][:,0])]*z[:,0]
    sx=(pg[:,None].float()*B[ids].float()).sum(-1)+unary
    sx[:,:16]=gpu(d.m['scores'][:,0,0])
    for keep in (1,14):
        extra=(sx[:,keep:].argsort(1,descending=True)[:,:16-keep]+keep).sort(1).values
        order=torch.cat([torch.arange(keep,device='cuda')[None].expand(d.n,-1),extra],1)
        chosen=ids.gather(1,order)
        new=gpu(d.raw).clone()
        new[:,:16]=chosen.int()
        un=new[:,1904:2016].view(torch.float32)
        un[:,:16]=unary.gather(1,order)
        scores=new[:,112:1904].view(torch.float32).view(d.n,7,16,16)
        scores[:,0]=sx.gather(1,order)[:,None]
        # Replace only the rows whose predecessors actually changed.
        changed=(order>=16)
        a,b=torch.where(changed)
        pred=(A[chosen[a,b]]*z[a,1]).float()
        row=B[gpu(d.cand[:,1])[a]].float()
        scores[a,1,b]=un[a,16:32]+(pred[:,None,:]*row).sum(-1)
        assert not bool((chosen[:,:keep]!=base[:,:keep]).any())
        yield keep,new
def replay(d,data,teacher,mask,v):
    n=d.n
    tr=torch.zeros(n,128,dtype=torch.int32,device='cuda')
    scratch=torch.zeros(64,dtype=torch.int32,device='cuda')
    b=scratch.data_ptr()
    reset(stream);setup(3,0,params.ctypes.data);cfg(38);mode(1)
    cfg17(v,params.ctypes.data+240,stream);cfg19(mask,theta.ctypes.data,zero.ctypes.data,stream)
    for i in range(n):
        p=data.data_ptr()+i*2169*4
        orig=teacher.data_ptr()+i*2169*4
        propose(tr.data_ptr()+i*512,p,p+448,p+7616,b,stream,orig+8608)
        verify(orig+8064,orig+8576,orig+8608,b+32,b+64,b+96,b+128,stream)
    assert scratch[32].item()==0
    x=tr.cpu().numpy().reshape(n,8,16)
    take=np.zeros(n,'i');path=np.zeros(n,'i')
    for j in range(1,8):
        ok=(x[:,j,10]==d.gold[np.arange(n),x[:,j,9]-1]) & (x[:,j,8]==path)
        path[ok]=j;take+=ok
    return take[d.mask]
print('group,task,mask,keep,n,sum,delta,wins,losses',flush=True)
for d in samples(['train','test','hold']):
    if d.name=='ledger':continue
    data=gpu(d.raw)
    def report(mask,keep,inp):
        y=replay(d,inp,data,mask,2)
        print(d.group,d.name,mask,keep,len(y),y.sum(),(y-base).sum(),(y>base).sum(),(y<base).sum(),sep=',',flush=True)
    ref=replay(d,data,data,0,0)
    assert np.array_equal(ref,d.accept[d.mask]),(d.name,(ref!=d.accept[d.mask]).sum())
    base=replay(d,data,data,0,2)
    for mask in [2,8,32,40,42]:report(mask,16,data)
    for keep,new in rerank(d):
        for mask in [0,42]:report(mask,keep,new)
