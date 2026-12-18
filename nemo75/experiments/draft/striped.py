def convert_ff(m,enabled):
    sync()
    for j in range(len(m.refs)//21):
        for k in (11,12):
            t=m.refs[j*21+k]
            if t is None:continue
            u=t.upper
            if bool(getattr(t,"stripe",0))==enabled:continue
            with torch.cuda.device(t.device):
                size=t.numel()*2//3072
                layout=(size//16,2,8,3072) if k==11 else (3072,size//16,2,8)
                axis=1 if k==11 else 2
                if enabled:
                    w=torch.cat([t,u.to(t.device)]).view(layout)
                    t.copy_(w.select(axis,0).reshape_as(t))
                    u.copy_(w.select(axis,1).contiguous().view_as(u))
                    t.stripe=k
                else:
                    w=torch.empty(layout,dtype=t.dtype,device=t.device)
                    w.select(axis,0).copy_(t.view_as(w.select(axis,0)))
                    w.select(axis,1).copy_(u.to(t.device).view_as(w.select(axis,1)))
                    t.copy_(w.view(2,*t.shape)[0])
                    u.copy_(w.view(2,*t.shape)[1])
                    t.stripe=0
                del w
    sync()
    m.lib.set_striped(int(enabled))
    m.lib.capture(1)
    m.lib.schedule(0)
    torch.cuda.empty_cache()
    memory()

def same_path(m,v):
    m.reset()
    m.residency.before_prefill()
    m.clear_hist()
    actual=[]
    for token in [1,13,37675,253,812]:
        m.step(token)
        actual.append(m.logits.cpu())
    for i in [2,3]:
        v.predict([3877,62,931][:i])
        actual.extend(list(v.logits[:i].cpu()))
        v.commit(i-1)
    m.reset()
    m.residency.before_prefill()
    bp.prefill(m,samples[0][0][:-1])
    m.step(samples[0][0][-1])
    actual.append(m.logits.cpu())
    return torch.stack(actual)
