"""Measure draft seed differences by suffix length on deterministic test values."""
import decode.propose as prop
from reference import rms
import torch

def seed_check():
    session.prefix=None
    session.ask(fixed_input(session,here,4,3840),16,reuse=False)
    m.reset()
    torch.cuda.empty_cache()
    g=torch.Generator(device=0)
    g.manual_seed(1005)
    x=torch.randn((4096,3072),device=0,dtype=torch.half,generator=g).float()
    ids=session.encode(fixed_input(session,here,4,4096),'low')
    w=pr.draft.w['mtp_norm_h.weight']
    report=[]
    installed=prop.rms
    for mode in ('default','fixed'):
        prop.rms=rms
        def per_row(z,w):
            # One block per row, unchanged launch and summation order.
            from batch.group import library,call
            out=torch.empty_like(z)
            with torch.cuda.device(z.device):call(library('fixed_norm').norm_rows,len(z),z,w,out)
            return out
        if mode=='fixed':
            if not (STATE/'fixed_norm.so').exists():break
            prop.rms=per_row
        try:
            full=prop.rms(x,w)
            pr.seed(ids,x)
            refk=pr.index.kv[:4096].clone()
            refi=pr.index.keys[:4096].clone()
            for n in (1,2,3,4,8,16,24,128,512,996,2047,3583,3587,4095):
                hashes=[]
                for start in range(0,min(4096-n+1,15*n),n):
                    sub=prop.rms(x[start:start+n],w)
                    pr.seed(ids[start:start+n],x[start:start+n],start)
                    a=(sub!=full[start:start+n]).sum().item()
                    b=(pr.index.kv[start:start+n]!=refk[start:start+n]).sum().item()
                    c=(pr.index.keys[start:start+n]!=refi[start:start+n]).sum().item()
                    hashes.append([a,b,c])
                total=list(map(sum,zip(*hashes)))
                print('seed',mode,n,len(hashes),total,flush=True)
                report.append(dict(mode=mode,n=n,repeats=len(hashes),rms=total[0],kv=total[1],keys=total[2]))
        finally:prop.rms=installed
    (here/'experiments/long/seed_bench.json').write_text(json.dumps(report,indent=2))

seed_check()
