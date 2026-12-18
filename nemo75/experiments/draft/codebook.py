def codebook(m):
    from batch.group import call,library
    import statistics
    torch.manual_seed(47)
    report=[]
    for d,head in enumerate(m.head):
        with torch.cuda.device(d):
            counts=torch.zeros(65536,dtype=torch.int32,device=d)
            for x in head.split(1024):
                idx=x.view(torch.int16).flatten().long()&65535
                counts.scatter_add_(0,idx,torch.ones_like(idx,dtype=torch.int32))
            present=counts.nonzero().flatten()
            assert len(present)<=4096
            inv=torch.full((65536,),-1,device=d,dtype=torch.int32)
            inv[present]=torch.arange(len(present),device=d,dtype=torch.int32)
            lut=present.short().view(torch.half)
            n=len(head)
            packed=torch.empty((n,2304),device=d,dtype=torch.short)
            errors=torch.zeros(1,device=d,dtype=torch.int32)
            lib=library('codebook')
            call(lib.store_codebook,n,head,inv,packed,errors)
            assert not errors.item()
            for width in [1,2,3]:
                h=torch.randn((width,3072),device=d)
                out=torch.empty((2,width,n),device=d)
                def project(mode):call(lib.project_head,n,width,mode,head,packed,lut,h,out[mode])
                project(0);project(1)
                assert torch.equal(out[0],out[1])
                row=dict(gpu=d,width=width,unique=len(lut),identical=True)
                for mode in [0,1]:
                    results=[]
                    for _ in range(5):
                        a=torch.cuda.Event(enable_timing=True)
                        b=torch.cuda.Event(enable_timing=True)
                        a.record()
                        for _ in range(25):project(mode)
                        b.record();b.synchronize()
                        results.append(round(a.elapsed_time(b)/25,5))
                    row['original' if not mode else 'lossless']=statistics.median(results)
                print(row,flush=True)
                report.append(row)
            del packed
    (here/'experiments/draft/codebook.json').write_text(json.dumps(report,indent=2))
    return report
