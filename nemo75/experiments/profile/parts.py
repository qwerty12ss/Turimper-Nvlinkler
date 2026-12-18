def components(n=2048):
    i=0
    p=m.refs[:21]
    x=torch.randn((n,3072),device=0,dtype=torch.half)
    z=bp.mm(x,p[6])
    q=torch.randn((n,4608),device=0)
    cache=torch.empty(2048,512,device=0)
    def clock(f):
        for _ in range(2): f()
        sync()
        t=time.perf_counter()
        for _ in range(8):f()
        sync()
        return round((time.perf_counter()-t)*125,3)
    print("qkv,gdp,mqa",clock(lambda:bp.mm(x,p[6])),clock(lambda:bp.gdp(z,*p[8:11],p[18],p[19])),clock(lambda:bp.attention(q,cache,0)))
    m.reset()
components()
