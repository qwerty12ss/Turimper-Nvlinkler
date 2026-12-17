"""Upper limit and actual first-parent reranking. No new target tokens."""
import sys,os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=os.environ["RESERVE_UUID"]
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,weights,np
import torch
torch.set_num_threads(3)
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(7,5)
def load(name):
    return torch.from_numpy(weights(slice(None),name)).to(device='cuda',dtype=torch.half)
W=load('lm_head.weight')
H,A,B=[load('candidate_selector.'+k) for k in ('hidden_projection.weight','predecessor_codebook','successor_codebook')]
def gpu(x):return torch.as_tensor(x,device='cuda')
for d in samples(['train','test','hold']):
    if d.name=='ledger':continue
    hidden=gpu(d.m['hidden'][:,:3]).contiguous()
    chunks=[]
    for rank in [0,1]:
        raw=np.load(d.path/f'r{rank}.npz')
        ids=gpu(np.delete(raw['initial'],raw['slots'])).long()+rank*124160
        updates=gpu(raw['swap']).long()+rank*124160
        q=(hidden@W[ids].T)
        vals,idx=q.topk(40)
        alt=[]
        for i in range(0,d.n,64):
            alt.append(torch.bmm(hidden[i:i+64],W[updates[i:i+64]].transpose(1,2)))
        qalt=torch.cat(alt)
        chunks.append((torch.cat([vals,qalt],2),torch.cat([ids[idx],updates[:,None].expand(-1,3,-1)],2)))
    logits,voc=[torch.cat(items,2)for items in zip(*chunks)]
    # Retain exact original IDs/ties, fill only with previously absent tokens
    base=gpu(d.cand[:,:3]).long()
    orig=gpu(d.m['unary'][:,:3])
    rawv,rawi=logits.topk(32)
    rawid=voc.gather(2,rawi)
    excluded=(voc[:,:,:,None]==base[:,:,None,:]).any(-1)
    extv,exti=logits.masked_fill(excluded,-float('inf')).topk(16)
    ids=torch.cat([base,voc.gather(2,exti)],-1)
    unary=torch.cat([orig,extv.float()],-1)
    h=hidden@H.T
    parent=torch.cat([gpu(d.m['ids'][:,:1]),base[:,:2,0]],1)
    edges=(A[parent].float()*h.float()).unsqueeze(2)*B[ids].float()
    scores=unary+edges.sum(-1)
    err=(scores[:,:,:16]-gpu(d.m['scores'][:,:3,0,:])).abs()
    via=ids.gather(2,scores.topk(16).indices)
    y=gpu(d.gold[:,:3])
    def hit(a):return (a==y[:,:,None]).any(-1)
    eq=(base[:,:,:,None]==rawid[:,:,None,:16]).any(-1).float().mean().item()
    best=(scores.argmax(-1)>=16)
    for k in range(3):
        m=gpu(d.mask&(d.accept==k))
        hits=[hit(a)[:,k] for a in (base,ids,via)]
        vals=[int((m&v).sum())for v in hits+[hits[2]&~hits[0],hits[0]&~hits[2],best[:,k],y[:,k]==ids[:,k].gather(1,scores[:,k].argmax(1,keepdim=True)).flatten()]]
        print(d.group,d.name,k,int(m.sum()),*vals,round(eq,6),round(err.mean().item(),5),round(err.max().item(),5),flush=True)
