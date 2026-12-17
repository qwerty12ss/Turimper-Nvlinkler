"""2-rank SM75 CUDA Graph A/B. Workload scaffolding adapted from H11-tests/qsa/bench.py and H12-short/qsa/measure.py."""
from pathlib import Path
import sys,os,datetime,json,tempfile,statistics,random
from types import SimpleNamespace
from generate import HERE,BASE
sys.path.insert(0,str(BASE))
import torch
import torch.distributed as dist
import h11qsa
from h11qsa import bind,issue
assert Path(h11qsa.__file__).resolve()==(BASE/'h11qsa.py').resolve()
def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    os.replace(temp,path)
def sync(rank):
    dist.barrier(device_ids=[rank])
    torch.cuda.synchronize()
def equality(x,y,msg):
    if not torch.equal(x,y):
        bad=(x!=y).nonzero()
        ij=tuple(bad[0].tolist())
        raise RuntimeError([msg,'differences',len(bad),'first',ij,int(x[ij]),int(y[ij])])
def metrics(times):
    a=sorted(times)
    return dict(p50_us=round(statistics.median(a),4),p95_us=round(a[int(.95*(len(a)-1))],4),
                min_us=round(a[0],4),mean_us=round(statistics.mean(a),4),runs_us=[round(t,4) for t in times])
def capture(rank,fn):
    sync(rank)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        fn()
    sync(rank)
    return g
def timing(rank,ops,args,repeat=1):
    for _ in range(2):
        for f in ops.values():f()
    sync(rank)
    # Identical record order on both ranks, even when some operations contain collectives.
    times={s:[] for s in ops}
    rng=random.Random(4377)
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record();b.record();b.synchronize()
    order=list(ops)
    for rep in range(args.rounds):
        rng.shuffle(order)
        for tag in order:
            dist.barrier(device_ids=[rank],async_op=True).wait()
            a.record()
            for _ in range(repeat):ops[tag]()
            b.record();b.synchronize()
            times[tag].append(a.elapsed_time(b)*1000/repeat)
    return {s:metrics(a) for s,a in times.items()}

class Decode:
    def __init__(self,rank):
        self.rank=rank
        self.page=576
        pages=(546816//4+self.page-1)//self.page
        self.q=torch.randn((8,4,128),dtype=torch.half,device='cuda')
        self.keys=torch.randn((8,1,128),dtype=torch.half,device='cuda')
        self.k=torch.randn((pages,self.page,1,128),dtype=torch.half,device='cuda')
        self.t=torch.randperm(pages,dtype=torch.int32,device='cuda').view(1,-1)
        self.pos=torch.zeros(8,dtype=torch.int64,device='cuda')
        self.v=torch.zeros(8,dtype=torch.int32,device='cuda')
        self.tree=torch.zeros((8,16),dtype=torch.int32,device='cuda')
        self.b=torch.empty((8,pages*self.page),dtype=torch.float32,device='cuda')
        self.s=torch.empty((8,((pages+1)//2)*self.page),dtype=torch.float32,device='cuda')
        self.w=torch.zeros(1048576,dtype=torch.uint8,device='cuda')
        self.o=torch.empty((8,512),dtype=torch.int32,device='cuda')
        self.local=torch.empty_like(self.o,dtype=torch.int64)
        self.gather=torch.empty((16,512),dtype=torch.int64,device='cuda')
        for x in self.q,self.keys,self.k,self.t:dist.broadcast(x,src=0)
        self.iselect=bind(BASE/'ready.so','ready75',4,1)
        self.sselect=bind(BASE/'shard.so','selectShard',4,3)
    def inputs(self,base,branch):
        if branch:paths=[[0],[0,1],[0,2],[0,1,3],[0,2,4],[0,1,3,5],[0,2,4,6],[0,1,3,5,7]]
        else:paths=[list(range(i+1)) for i in range(8)]
        tree=[]
        for path in paths:
            tree.append(path+[-1]*(8-len(path))+[path[-2] if len(path)>1 else -1,len(path)-1]+[0]*6)
        self.tree.copy_(self.tree.new_tensor(tree))
        self.pos.copy_(self.tree[:,9].long()+base)
        self.v.copy_(((self.pos+1)//4).int())
    def select(self,mode,local=None):
        self.w[:128].zero_()
        if mode=='B':issue(self.iselect,self.b,self.v,self.o,self.w,self.b.shape[1])
        else:issue(self.sselect,self.s,self.v,self.local if local is None else local,self.w,self.s.shape[1],self.rank,self.page)

VARS={'R6':19,'w4':19,'w5':28,'w3':29}
def worker(rank,init,path,seed,rounds):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
    dist.init_process_group('nccl',init_method=init,rank=rank,world_size=2,timeout=datetime.timedelta(seconds=180))
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=rank)):
            torch.manual_seed(seed)
            d=Decode(rank)
            reference=bind(BASE/'qsa12.so','run12',8,8)
            candidate=bind(HERE/'qsa/qsa12.so','run12',8,8)
            join=bind(BASE/'libqsa10.so','merge10',3,1)
            pair=h11qsa.pair_rendezvous(dist.group.WORLD,rank,None)
            def run(m,id):
                z=d.b if m=='B' else d.s
                issue(reference if id=='R6' else candidate,d.q,d.k,d.t,d.v,z,d.keys,d.pos,d.tree,
                    z.shape[1],d.q.stride(0),d.q.stride(1),d.k.stride(0),d.page,-1 if m=='B' else rank,0,VARS[id])
            def select(m,layer):
                slot=layer%2
                d.select(m,pair.local[slot])
                if m=='S':
                    pair.handle.barrier(channel=slot)
                    issue(join,pair.local[slot],pair.peer[slot],d.o,1)
            def window(m,id,full):
                for i in range(10):
                    run(m,id)
                    if full:select(m,i)
            def checked(actual,ref,msg):
                local=(actual!=ref).sum().to(torch.int64)
                dist.all_reduce(local,op=dist.ReduceOp.SUM)
                if local.item():raise RuntimeError(('bitwise mismatch',msg,'both ranks',int(local)))
            records=[]
            checks=[]
            dense=d.k
            real=torch.empty_strided(dense.shape,(6635520,128,128,1),device='cuda',dtype=torch.half)
            real.copy_(dense)
            edge=576*4*128
            contexts=[131072+i for i in range(4)]+[262144,524288,524301,edge-4,edge-1,edge,edge+1,546808]
            for layout in ['pitch','dense']:
                d.k=real if layout=='pitch' else dense
                for it,pos in enumerate(contexts):
                    d.q.normal_();d.keys.normal_()
                    if it==1:d.q[1].zero_()
                    if it==5:d.keys.fill_(.25)
                    for x in d.q,d.keys:dist.broadcast(x,src=0)
                    for branch in [False,True]:
                        d.inputs(pos,branch)
                        for m,z in [('B',d.b),('S',d.s)]:
                            for var in VARS:
                                z.fill_(-1.)
                                run(m,var)
                                select(m,0);select(m,1)
                                if var=='R6':
                                    scores=z.view(torch.int32).clone()
                                    ids=d.o.clone()
                                else:
                                    checked(z.view(torch.int32),scores,(layout,pos,branch,m,var,'fp32'))
                                    checked(d.o,ids,(layout,pos,branch,m,var,'top512'))
                            checks.append(dict(layout=layout,position=pos,tree=branch,mode=m,
                                               written=int((z!=-1).sum()),ids=ids.numel()))
                if rank==0:print('QSA bitwise OK',layout,'R6 vs',VARS,'through',len(checks),'cases/rank',flush=True)
                for k in [128,256,512]:
                    d.inputs(k*1024-2,True)
                    for m,z in [('B',d.b),('S',d.s)]:
                        for full in [True,False]:
                            names=['R6','w5','w3']
                            for var in names:window(m,var,full)
                            graphs={var:capture(rank,lambda v=var:window(m,v,full)) for var in names}
                            for var,g in graphs.items():
                                z.fill_(-1.)
                                if full:d.o.fill_(-1)
                                g.replay()
                                if var=='R6':
                                    scores=z.view(torch.int32).clone()
                                    if full:ids=d.o.clone()
                                else:
                                    checked(z.view(torch.int32),scores,(layout,k,m,full,var,'graph_fp32'))
                                    if full:checked(d.o,ids,(layout,k,m,full,var,'graph_ids'))
                            ops={v:g.replay for v,g in graphs.items()}
                            t=timing(rank,ops,SimpleNamespace(rounds=rounds),repeat=2)
                            sync(rank)
                            tag='score_select_merge' if full else 'score'
                            records.append(dict(layout=layout,k=k,mode=m,op=tag,t=t))
                            save(path/f'qsa{rank}.json',dict(records=records,checks=checks,variants=VARS,seed=seed,
                                                           layers=10,rounds=rounds,bitwise=True))
                            if rank==0:print('QSA',k,layout,m,tag,{v:round(a['p50_us'],2) for v,a in t.items()},flush=True)
                            del ops,graphs,g
    finally:
        dist.destroy_process_group()
if __name__=='__main__':
    path=Path(sys.argv[1]).resolve()
    assert torch.cuda.device_count()==2
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        torch.multiprocessing.spawn(worker,nprocs=2,args=((Path(tmp)/'nccl.init').as_uri(),path,1316,int(sys.argv[2])),join=True)
