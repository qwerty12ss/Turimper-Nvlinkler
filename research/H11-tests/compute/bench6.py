"""Sequential vs auxiliary BA stream for 30 real GDN layers on each rank."""
from core import *
@torch.inference_mode()
def run():
    streams=init();gs={};tests={};refs=[];keep=[]
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            weights=[projection(l,r) for l in layers]
            assert all(q.shape==(6144,2048) and b.shape==(32,2048) for q,b in weights)
            xs=load_x(r);aux=torch.cuda.Stream(device=r)
            ev=[(torch.cuda.Event(),torch.cuda.Event()) for _ in layers]
            def serial(x):
                return [(torch.nn.functional.linear(x,q),torch.nn.functional.linear(x,b)) for q,b in weights]
            ref=[serial(x) for x in xs];s.synchronize()
            keep.extend((weights,xs,aux,ev,ref))
            for name in ('H10','ba_first','qkvz_first'):
                out=[(torch.empty_like(q),torch.empty_like(b)) for q,b in ref[0]]
                keep.append(out)
                def execute(x):
                    for (q,b),(vq,vb),(start,done) in zip(weights,out,ev):
                        if name=='H10':
                            torch.mm(x,q.T,out=vq);torch.mm(x,b.T,out=vb)
                        else:
                            start.record(s)
                            if name=='qkvz_first':torch.mm(x,q.T,out=vq)
                            with torch.cuda.stream(aux):
                                aux.wait_event(start);torch.mm(x,b.T,out=vb);done.record(aux)
                            if name=='ba_first':torch.mm(x,q.T,out=vq)
                            s.wait_event(done)
                errors=0
                for x,truth in zip(xs,ref):
                    execute(x);errors+=diff(truth,out)
                g=capture(s,lambda:execute(xs[0]),1)
                errors+=diff(ref[0],out)
                gs[r,name]=g
                tests[r,name]=dict(bitdiff=errors,layers=30,records=3,graph_check=1)
    measure(6,'qkvz_ba',gs,streams,tests,unit=30,replays=6)
if __name__=='__main__':run()
