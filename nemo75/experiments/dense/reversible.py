from batch.group import call,library
from statistics import median
def reversible(m):
    lib=library('prof/reversible')
    report=[]
    for d,head in enumerate(m.head):
        with torch.cuda.device(d):
            n=len(head)
            packed=torch.empty((n,2496),device=d,dtype=torch.short)
            errors=torch.zeros(1,device=d,dtype=torch.int32)
            call(lib.pack,n,head,packed,errors)
            assert not errors.item(),errors.item()
            for width in [1,2,3]:
                h=torch.randn((width,3072),device=d)
                out=torch.empty((3,width,n),device=d)
                def project(mode):call(lib.project_head,n,width,mode,head,packed,h,out[mode])
                for i in range(3):project(i)
                assert all(torch.equal(out[0],x) for x in out)
                times=[[],[],[]]
                for rep in range(5):
                    for mode in ([0,1,2] if rep%2==0 else [2,1,0]):
                        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                        a.record()
                        for _ in range(20):project(mode)
                        b.record();b.synchronize()
                        times[mode].append(round(a.elapsed_time(b)/20,5))
                item=dict(gpu=d,width=width,bitwise=True,ms=[median(v) for v in times])
                report.append(item)
                print('reversible',item,flush=True)
            del packed
    (here/'experiments/dense/reversible.json').write_text(json.dumps(report,indent=2))
    torch.cuda.empty_cache()
    return report
reversible_rows=reversible(m)
