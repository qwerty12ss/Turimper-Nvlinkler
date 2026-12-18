def compare_parallel():
    from batch.group import library,call
    torch.manual_seed(42)
    reports=[]
    for n in [2049,2079,4096,8192,16384,32768,65536,131072,262143,262144]:
        for rows in (1,3):
            rows=min(rows,n-2048)
            if rows==1 and n==2049 and any(r['n']==n for r in reports):continue
            base=torch.tensor([n-rows],device=0,dtype=torch.int32)
            scores=torch.randn(rows,n,device=0)
            tmp=torch.empty((rows,library("parallel").batch_parallel_bytes()),device=0,dtype=torch.uint8)
            a=torch.empty((rows,2048),dtype=torch.int32,device=0)
            b=torch.empty_like(a)
            def existing():call(library("rank").batch_select,rows,n-rows,n,scores,a)
            def parallel():call(library("parallel").batch_parallel,rows,n,scores,base,b,tmp)
            for k in range(5):
                if k==1:scores.zero_()
                if k==2:scores.normal_().round_()
                if k==3:scores.uniform_(-.001,.001)
                if k==4:scores.normal_()
                existing()
                parallel()
                assert torch.equal(a,b),(n,k,rows,(a!=b).sum().item())
            report=dict(n=n,rows=rows)
            for name,fn in [('old',existing),('parallel',parallel)]:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(10):fn()
                graph.replay()
                t0=torch.cuda.Event(enable_timing=True)
                t1=torch.cuda.Event(enable_timing=True)
                t0.record()
                for _ in range(10):graph.replay()
                t1.record()
                t1.synchronize()
                report[name]=round(t0.elapsed_time(t1)*10,3)
            print(report,flush=True)
            reports.append(report)
            (here/'experiments/profile/parallel.json').write_text(json.dumps(reports,indent=2))
    return reports
