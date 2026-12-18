def trace_ids(m,samples):
    tracks=[]
    for p,out,pf,dc in samples:
        m.reset()
        m.clear_hist()
        rows=[]
        bp.prefill(m,p[:-1])
        m.step(p[-1])
        assert torch.equal(torch.stack([t.cpu() for t in m.hist.values()]),pf)
        m.clear_hist()
        for x in out[:-1]:
            m.step(x,False)
            rows.append(torch.cat([t.to(0) for t in m.hist.values()]))
        data=torch.stack(rows).view(-1,len(m.hist),512)
        mask=data.diff(dim=0,prepend=torch.zeros_like(data[:1]))
        assert (mask.min()==0 and mask.max()==1)
        traces=mask.cpu()
        assert torch.equal(traces.sum(0),dc)
        print(len(p),len(traces),'ok')
        tracks.append((pf,traces))
    return tracks
tracks=trace_ids(m,samples)
