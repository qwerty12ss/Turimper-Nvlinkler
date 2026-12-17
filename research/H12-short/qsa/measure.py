from pathlib import Path
import sys,os,datetime,json,tempfile,statistics,time
from types import SimpleNamespace
here=Path(__file__).parent.resolve()
orig=here.parents[1]/'H11-tests/qsa'
sys.path.insert(0,str(orig))
import bench as b
from bench import torch,dist,issue,bind,capture,timing,sync,h11qsa
src=Path(os.environ['ek'])
assert (src/'STOP').exists()
q=bind(here/'qsa12.so','run12',8,8)
join=bind(src/'libqsa10.so','merge10',3,1)
opts=json.loads((here/'variants.json').read_text())
def worker(rank,init,path,subset,seed,rounds):
    torch.set_num_threads(1);torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
    dist.init_process_group('nccl',init_method=init,rank=rank,world_size=2,timeout=datetime.timedelta(seconds=180))
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=rank)):
            torch.manual_seed(seed)
            d=b.Decode(rank)
            fast=h11qsa.pair_rendezvous(dist.group.WORLD,rank,d.merge)
            def run(m,id):
                if id==-1:d.score(m,0);return
                z=d.b if m=='B' else d.s
                issue(q,d.q,d.k,d.t,d.v,z,d.keys,d.pos,d.tree,z.shape[1],d.q.stride(0),d.q.stride(1),d.k.stride(0),d.page,-1 if m=='B' else rank,0,id)
            def operation(m,layer):
                slot=layer%2
                d.select(m,fast.local[slot])
                if m=='S':
                    fast.handle.barrier(channel=slot)
                    issue(join,fast.local[slot],fast.peer[slot],d.o,1)
            def window(m,id,full):
                for i in range(10):
                    run(m,id)
                    if full:operation(m,i)
            bad={};records={}
            # Real page pitch from captured shapes. Only touched keys are written.
            dense=d.k
            real=torch.empty_strided(dense.shape,(6635520,128,128,1),device='cuda',dtype=torch.half)
            real.copy_(dense)
            for layout in ['pitch','dense']:
                d.k=real if layout=='pitch' else dense
                valid=set(subset);scores=0;ids=0
                for it,pos in enumerate([131072+i for i in range(4)]+[262144,524288,524301,576*4*128-4,576*4*128-1,576*4*128,576*4*128+1,546808]):
                    d.q.normal_();d.keys.normal_()
                    if it==1:d.q[1].zero_()
                    if it==5:d.keys.fill_(.25)
                    for x in d.q,d.keys:dist.broadcast(x,src=0)
                    d.inputs(pos,it%2==0)
                    for m,z in [('B',d.b),('S',d.s)]:
                        z.fill_(-1.);run(m,-1);gold=z.view(torch.int32).clone()
                        scores+=int((z!=-1).sum())
                        for v in sorted(valid):
                            z.fill_(-1.);run(m,v)
                            if not torch.equal(gold,z.view(torch.int32)):
                                bad[str(v)]=(layout,pos,m,int((gold!=z.view(torch.int32)).sum()))
                                valid.remove(v)
                        ok=torch.tensor([i in valid for i in subset],device='cuda',dtype=torch.int32)
                        dist.all_reduce(ok,op=dist.ReduceOp.MIN)
                        valid=set(v for v,yes in zip(subset,ok.tolist()) if yes)
                    # Compare the selected ID list, including order and page boundaries.
                    for m in 'BS':
                        run(m,-1);operation(m,0);operation(m,1);reference=d.o.clone()
                        for v in sorted(valid):
                            run(m,v);operation(m,0);operation(m,1)
                            b.equality(d.o,reference,(it,m,v))
                        ids+=reference.numel()
                assert valid,(bad,rank)
                print('valid',rank,layout,sorted(valid),'bad',list(bad.items())[:2],flush=True)
                for k,m in [(128,'B'),(256,'S'),(512,'S')]:
                    d.inputs(k*1024-2,True)
                    names=[-1]+sorted(valid)
                    for v in names:window(m,v,True)
                    graphs={v:capture(rank,lambda:window(m,v,True)) for v in names}
                    for v,g in graphs.items():
                        g.replay()
                        if v==-1:oracle=d.o.clone()
                        else:b.equality(d.o,oracle,(m,v,'graph'))
                    ops={v:g.replay for v,g in graphs.items()}
                    measurements=timing(rank,ops,SimpleNamespace(rounds=rounds),repeat=2)
                    sync(rank)
                    records[layout+str(k)]=dict(scores=scores,ids=ids,mode=m,t=measurements)
                    (path/f'gpu{rank}.json').write_text(json.dumps(dict(records=records,reject=bad,opts=opts,seed=seed)))
                    print(k,layout,rank,sorted((round(z['p50_us'],2),i) for i,z in measurements.items())[:4],flush=True)
                    del ops,graphs
    finally:dist.destroy_process_group()
if __name__=='__main__':
    path=here/sys.argv[1]
    path.mkdir(exist_ok=False)
    subset=list(range(len(opts))) if sys.argv[2]=='all' else [int(x) for x in sys.argv[2].split(',')]
    assert torch.cuda.device_count()==2
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        torch.multiprocessing.spawn(worker,nprocs=2,args=((Path(tmp)/'nccl.init').as_uri(),path,subset,int(sys.argv[3]),int(sys.argv[4])),join=True)
