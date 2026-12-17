"""Standalone publication microbenchmark on spare SM75. No engine hook replacement in service."""
import test_tp as h
import math,time,os,csv,hashlib,statistics,tempfile
from pathlib import Path
from shared import LocalWire,msize
from h22_inner import pack13
from h22_fit import SHAPES,BITS
t=h.t;dist=h.dist
@t.inference_mode()
def measure(eng,root,r,rank):
    rows=[]
    def digest():
        op=eng.op
        key=hashlib.sha256()
        for x in (op.p,op.c,op.params,op.D,op.I,op.J,op.N,op.T,op.G):
            key.update(x.contiguous().cpu().numpy().tobytes())
        return key.digest()
    for b in [1,511]:
        local=LocalWire(eng,root,b)
        data=[t.randn(msize(b),dtype=t.float16,device='cpu')*.003 for _ in range(3)] if rank==0 else [None]*3
        if rank==0:
            for image in data:
                off=0
                for name,shape in SHAPES.items():
                    if not b&BITS[name]:continue
                    size=math.prod(shape)
                    if name in ('D','J'):
                        part=image[off:off+size]
                        part.copy_(pack13(part.float()))
                    off+=size
                assert off==msize(b)
        def put(mode,d):
            if mode:local.update(d)
            else:
                assert eng.handshake(1)
                eng.broadcast(d,b)
        for k in range(3):
            put(0,data[k]);ref=digest()
            put(1,data[(k+1)%3]);assert digest()!=ref
            put(1,data[k]);assert ref==digest()
            a=t.tensor(list(ref),dtype=t.uint8,device='cpu')
            hashes=[t.empty_like(a) for _ in range(2)]
            dist.all_gather(hashes,a)
            assert t.equal(*hashes)
        for i in range(-4,41):
            for m in ((0,1) if i%2 else (1,0)):
                d=data[(i+m)%3]
                t.cuda.synchronize();dist.barrier()
                start=time.perf_counter_ns()
                put(m,d)
                t.cuda.synchronize()
                dt=(time.perf_counter_ns()-start)/1000.
                if i>=0:rows.append((b,i,m,rank,dt))
        eng.op.restore()
        for m in (0,1):
            xs=sorted(a[4] for a in rows if a[0]==b and a[2]==m)
            print('shared',rank,b,m,statistics.median(xs),xs[38],flush=True)
    with (root/f'out{rank}').open('w') as f:csv.writer(f,lineterminator='\n').writerows(rows)
def child(rank,directory):
    os.sched_setaffinity(0,{12+rank})
    h.run=measure
    h.child(rank,directory)
if __name__=='__main__':
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='wire22-') as td:
        root=Path(td)
        t.multiprocessing.spawn(child,args=(td,),nprocs=2)
        out=Path('data/shared.csv')
        with out.open('x') as f:
            f.write('bits,trial,local,rank,us\n')
            for i in (0,1):f.write((root/f'out{i}').read_text())
    print('shared OK')
