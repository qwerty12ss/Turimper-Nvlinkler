def profile_idx(k=5,n=1024,pos=520192):
    idx=m.indices[k]
    d=idx.rank
    with torch.cuda.device(d):
        x=torch.randn((n,3072),device=d,dtype=torch.half)
        z=torch.randn((n,4608),device=d)
        idx.forward(x,z,pos)
        sync()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            idx.forward(x,z,pos)
            sync()
    times=Counter()
    for e in prof.events():
        if e.device_type.name=='CUDA':
            times[e.name.split('(')[0].split('void ')[-1]]+=e.time_range.elapsed_us()/1000
    print(k,times.most_common(6),sum(times.values()))
    return dict(times)
print(free())
(lab/'index_profile.json').write_text(json.dumps({i:profile_idx(i) for i in [min(m.indices),max(m.indices)]},indent=2))
torch.cuda.empty_cache()
print(free())
