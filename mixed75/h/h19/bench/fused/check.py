"""Standalone correctness checks on a designated test SM75. No target model, no network."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=os.environ['RESERVE_UUID']
import torch,fast19
assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,5)
torch.manual_seed(176)
for trial in range(256):
    p=[];candidates=[];values=[]
    for rank in [0,1]:
        active=torch.randperm(24576,device='cuda',dtype=torch.int32)
        v,loc=torch.randn(7,128,device='cuda').topk(32)
        if trial%4==0:v=(v*3).round()
        if trial%8==0:v.fill_(-float('inf'))
        if trial%2:v=v.half()
        if (trial//2)%2:loc=loc.int()
        p.append(fast19.pack(v,loc,active,rank*124160))
        candidates.append(active[loc.long()].long()+rank*124160)
        values.append(v.float())
    ids,v=fast19.merge(torch.cat(p))
    orig=torch.cat(candidates,1);vals=torch.cat(values,1)
    order=vals.argsort(dim=1,descending=True,stable=True)
    refi=orig.gather(1,order);refv=vals.gather(1,order)
    for a,b in [(ids,refi),(v,refv)]:
        assert torch.equal(a[:7],b[:,:16])
        assert torch.equal(a[7],b[0,16:32])
        assert torch.equal(a[8],b[1,:16])
    scores=torch.randn(1,9,16,16,device='cuda')
    if trial%5==0:scores.round_()
    if trial%17==0:scores.fill_(-float('inf'))
    score=torch.cat([scores[0,0],scores[0,7]],1)
    idx=score[0,14:].argsort(descending=True,stable=True)[:2]+14
    keep=torch.cat([torch.arange(14,device='cuda'),idx.sort().values])
    exp=scores[:,:7].clone()
    exp[0,0]=score[:,keep]
    exp[0,1]=torch.cat([scores[0,1],scores[0,8]])[keep]
    ci,cv,cs=fast19.choose(ids[None],v[None],scores)
    assert torch.equal(cs,exp) and torch.equal(ci[0,0],refi[0,keep]) and torch.equal(cv[0,0],refv[0,keep])
print('256 cases matched incl tied logits, only-in-one-rank winners, both ID widths and dtype widths')
