from batch.group import library, call
def compare_mqa(n=2048,pos=0):
    q=torch.randn(n,4096,device=0).half()
    kv=torch.randn(pos+n,512,device=0).half()
    out=torch.empty_like(q)
    ids=torch.stack([torch.randperm(min(pos+j+1,pos+n),device=0)[:2048].int() if pos+j>=2048 else torch.arange(2048,dtype=torch.int32,device=0) for j in range(n)]) if pos+n>2048 else None
    def launch():
        call(library('mqa').batch_attention,n,pos,4096,q,kv,ids,out)
    launch()
    sync()
    t=time.perf_counter()
    for _ in range(10):launch()
    sync()
    print(n,pos,(time.perf_counter()-t)*100)
    for r in (0,1,16,n//2,n-1):
        block=kv[:r+pos+1] if r+pos<2048 else kv[ids[r].long()]
        k,v=block.float().chunk(2,dim=-1)
        ref=(q[r].view(16,256).float() @ k.T/16).softmax(-1) @ v
        torch.testing.assert_close(out[r].float(),ref.flatten(),rtol=.002,atol=.0007)
    print("sampled attention outputs agree with CPU formula (Torch on GPU)")
compare_mqa()
compare_mqa(512,2560)
