def multiscore():
    from batch.group import library,call
    torch.cuda.set_device(0)
    torch.manual_seed(3764)
    results=[]
    for n in (2079,4096,8192,32768,65536,131072,262143,262144):
        keys=torch.randn((n,128),device=0,dtype=torch.half)
        table=torch.tensor([0,keys.data_ptr()],dtype=torch.int64,device=0)
        for width in (2,3):
            q=torch.randn((width,512),device=0)
            kw=torch.randn((width,132),device=0)
            pos=torch.tensor([n-width],device=0,dtype=torch.int)
            ref=torch.zeros((width,n),device=0)
            out=torch.zeros_like(ref)
            times={}
            for blocks in (0,128,256,512,1024,2048):
                def run():call(library("multiscore").many_score,width,n,blocks,q,kw,table,pos,out if blocks else ref)
                run()
                if blocks:
                    assert torch.equal(out,ref),((out-ref).abs().max().item(),(out!=ref).sum().item())
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for j in range(10):run()
                g.replay()
                a=torch.cuda.Event(enable_timing=True)
                b=torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(10):g.replay()
                b.record()
                b.synchronize()
                times[blocks]=round(a.elapsed_time(b)*10,3)
            print(n,width,times,flush=True)
            results.append(dict(n=n,width=width,microseconds=times))
            (here/'experiments/long/multiscore.json').write_text(json.dumps(results,indent=2))
    return results
