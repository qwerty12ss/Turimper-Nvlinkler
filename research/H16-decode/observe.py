def attach16(p, out):
    import torch, numpy as np, wide, k7_routes as routes
    from pathlib import Path
    if not p.rank in (0,1): raise RuntimeError('rank')
    n=4608
    buf=lambda *shape: torch.empty((n,*shape),dtype=torch.int32,pin_memory=True)
    tree,path,count,proposals,target,rawtop=buf(8,16),buf(8),buf(1),buf(8),buf(8),buf(7)
    experts=buf(40,8,8)
    orig=wide.verify
    i=0
    def track(t,b,s,c):
        nonlocal i
        j=i
        proposals[j].copy_(b.input_ids.view(-1),non_blocking=True)
        target[j].copy_(t.view(-1),non_blocking=True)
        tree[j].copy_(wide.tree,non_blocking=True)
        rawtop[j].copy_(wide.original_draft,non_blocking=True)
        experts[j].copy_(routes.current,non_blocking=True)
        result=orig(t,b,s,c)
        path[j].copy_(wide.path,non_blocking=True)
        count[j].copy_(c.view(-1)[:1],non_blocking=True)
        i+=1
        return result
    wide.verify=track
    def finish():
        wide.verify=orig
        torch.cuda.synchronize()
        np.savez(Path(out)/f'r{p.rank}.npz',**{k:v[:i].numpy() for k,v in zip(
            ('tree','path','count','ids','target','rawtop','experts'),
            (tree,path,count,proposals,target,rawtop,experts))})
        print('H16 traced',p.rank,i,flush=True)
    return finish
