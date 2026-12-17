"""Tests 8, 9 and 11. Two SM75 devices required. Run only via the lab GPU gate."""
from pathlib import Path
import hashlib,os,sys,datetime,argparse,json,statistics,random,tempfile,time,importlib.util
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('TMPDIR','/dev/shm')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'local-model-router/qwen4-mixed75-h10-apc'
LAB=ROOT/'reports/qwen4-35b-sm75-tp2-20261204/performance/tp2-H10-lab-1215/qsa'
os.environ.setdefault('TRITON_CACHE_DIR','/dev/shm/h11-qsa-triton-'+str(os.getuid()))
os.environ.setdefault('CUDA_CACHE_PATH','/dev/shm/h11-qsa-driver-'+str(os.getuid()))
import torch
import torch.distributed as dist
import h11qsa
from h11qsa import bind, issue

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
        self.bscore=bind(SRC/'.build/libpaged.so','run_page',5,7)
        self.iselect=bind(SRC/'ready.so','ready75',4,1)
        self.sselect=bind(SRC/'shard.so','selectShard',4,3)
        self.merge=bind(SRC/'libp7.so','merge_p7',3,0)
        # Import only the reference score wrapper and its Triton kernel.
        spec=importlib.util.spec_from_file_location('h10_shard_reference',SRC/'shard75.py')
        self.ref=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=self.ref
        spec.loader.exec_module(self.ref)
    def inputs(self,base,branch):
        if branch:paths=[[0],[0,1],[0,2],[0,1,3],[0,2,4],[0,1,3,5],[0,2,4,6],[0,1,3,5,7]]
        else:paths=[list(range(i+1)) for i in range(8)]
        tree=[]
        for path in paths:
            tree.append(path+[-1]*(8-len(path))+[path[-2] if len(path)>1 else -1,len(path)-1]+[0]*6)
        self.tree.copy_(self.tree.new_tensor(tree))
        self.pos.copy_(self.tree[:,9].long()+base)
        self.v.copy_(((self.pos+1)//4).int())
    def score(self,mode,which):
        q,k,t,v=self.q,self.k,self.t,self.v
        if mode=='S':z=self.s;r=self.rank
        else:z=self.b;r=-1
        if which<0:
            if mode=='S':
                self.ref.half(q,k,t,v,z,self.page,r,self.keys,self.pos,self.tree)
            else:
                issue(self.bscore,q,k,t,v,z,z.shape[1],q.stride(0),q.stride(1),k.stride(0),self.page,1,0)
                self.ref._local_scores[(1,)](q,self.keys,self.pos,self.tree,z,q.stride(0),q.stride(1),z.stride(0),0,0,num_warps=1)
        else:
            h11qsa.score(q,k,t,v,z,self.page,r,self.keys,self.pos,self.tree,which)
    def select(self,mode,local=None):
        self.w[:128].zero_()
        if mode=='B':issue(self.iselect,self.b,self.v,self.o,self.w,self.b.shape[1])
        else:issue(self.sselect,self.s,self.v,self.local if local is None else local,self.w,self.s.shape[1],self.rank,self.page)
    def distributed_output(self,mode):
        self.select(mode)
        if mode=='S':
            dist.all_gather_into_tensor(self.gather,self.local)
            issue(self.merge,self.gather[:8],self.gather[8:],self.o)
        return self.o.clone()

def tailcheck(d,rank,contexts):
    passed={m:[True]*3 for m in 'BS'}
    differences={m:[0]*3 for m in 'BS'}
    comparisons={m:0 for m in 'BS'}
    total_ids=0
    for i,base in enumerate(contexts):
        # Rotate q/key values and add zero/equal entries. Preserve replication on both GPUs.
        d.q.normal_()
        d.keys.normal_()
        if i%7==3:d.q[:2].zero_()
        if i%11==4:d.keys[2:6].fill_(.125)
        for tensor in d.q,d.keys:dist.broadcast(tensor,src=0)
        for branch in [False,True]:
            d.inputs(base,branch)
            oracle=None
            for m,z in [('B',d.b),('S',d.s)]:
                z.fill_(-1.)
                d.score(m,-1)
                scores=z.view(torch.int32).clone()
                ids=d.distributed_output(m)
                if m=='B':oracle=ids
                else:equality(ids,oracle,('H10 B/S',base,branch))
                comparisons[m]+=int((scores!=-1082130432).sum())
                for order in range(3):
                    z.fill_(-1.)
                    d.score(m,order)
                    diff=int((scores!=z.view(torch.int32)).sum())
                    differences[m][order]+=diff
                    passed[m][order]&=diff==0
                total_ids+=ids.numel()
    candidates=torch.tensor([all(passed[m][x] for m in 'BS') for x in range(3)],dtype=torch.int32,device='cuda')
    dist.all_reduce(candidates,op=dist.ReduceOp.MIN)
    good=candidates.nonzero().view(-1).cpu().tolist()
    report={'contexts':contexts,'evaluated_scores':comparisons,'ref_B_S_ids':total_ids//2,'fp32_bitdiff_by_order':differences,'valid_orders':good}
    if not good:raise RuntimeError(('no exact candidate',report))
    order=good[0]
    count=0
    for i,base in enumerate(contexts):
        for branch in (False,True):
            d.inputs(base,branch)
            for m,z in [('B',d.b),('S',d.s)]:
                d.score(m,-1);ids=d.distributed_output(m)
                d.score(m,order);test=d.distributed_output(m)
                equality(ids,test,('H11',m,base,branch))
                count+=ids.numel()
    report.update(order=order,id_count=count,id_differences=0)
    return order,report

def dump_result(rank,args,number,report):
    report["libsha"]=hashlib.sha256((HERE/"libqsa11.so").read_bytes()).hexdigest()
    if number==8:report["tailsha"]=hashlib.sha256((HERE/"tail11.so").read_bytes()).hexdigest()
    save(args.output/f't{number}-r{rank}.json',report)
    for row in report.get('cases',[]):
        print('test',number,'rank',rank,row['case'],{n:m['p50_us'] for n,m in row['timings'].items()},flush=True)

def setup_single(group,rank,merge):
    import torch.distributed._symmetric_memory as sym
    local=sym.empty((8,512),dtype=torch.int64,device=torch.device('cuda',rank))
    h=sym.rendezvous(local,group)
    peer=h.get_buffer(rank^1,(8,512),torch.int64)
    def exchange(out):
        h.barrier(channel=0)
        issue(merge,local,peer,out)
        h.barrier(channel=1)
    return local,exchange

def do8(rank,args):
    d=Decode(rank)
    cases=[131072+i for i in range(4)]+[262144+i for i in range(4)]+[524288+i for i in range(4)]
    cases.extend([4*576*97-4,4*576*98-1,4*16*4096-2,4*16*4097-3])
    order,checks=tailcheck(d,rank,cases)
    report={'test':8,'rank':rank,'checks':checks,'cases':[]}
    print('tail-check',rank,checks,flush=True)
    local,join=setup_single(dist.group.WORLD,rank,d.merge)
    for length,mode in [(128,'B'),(256,'S'),(512,'S')]:
        d.inputs(length*1024-2,True)
        d.score(mode,-1)
        oracle=d.distributed_output(mode)
        def window(which,full):
            for _ in range(10):
                d.score(mode,which)
                if full:
                    d.select(mode,local)
                    if mode=='S':join(d.o)
        names={'h10_score':(-1,False),'h11_score':(order,False),
               'h10_select':(-1,True),'h11_select':(order,True)}
        for w,f in names.values():window(w,f)
        graphs={name:capture(rank,lambda:window(w,f)) for name,(w,f) in names.items()}
        for name,g in graphs.items():
            g.replay()
            if name.endswith('_select'):equality(d.o,oracle,'replay '+name)
        ops={n:g.replay for n,g in graphs.items()}
        for _ in range(20):
            for f in ops.values():f()
        report['cases'].append(dict(case=f'{length}{mode}',k=length,graph=mode,layers=10,timings=timing(rank,ops,args,repeat=2)))
    dump_result(rank,args,8,report)

def do9(rank,args):
    d=Decode(rank)
    group=dist.group.WORLD
    slow,old=setup_single(group,rank,d.merge)
    fast=h11qsa.pair_rendezvous(group,rank,d.merge)
    # Different IDs on every layer and every replay catch use-after-rewrite.
    inputs=torch.empty((10,8,512),dtype=torch.int64,device='cuda')
    outputs=torch.empty((10,8,512),dtype=torch.int32,device='cuda')
    idx=torch.arange(1024,device='cuda',dtype=torch.int64)[None,None,:]
    offs=torch.arange(80,device='cuda',dtype=torch.int64).view(10,8,1)
    def new_data(epoch):
        ids=(idx*537+epoch*13+offs*5)%1024
        scores=((ids+offs*11+epoch*3)%23).float()
        if epoch%7==3:scores.zero_()
        keys=(scores.view(torch.int32).long()<<32)|(0xffffffff-ids)
        inputs.copy_(keys[:,:,rank*512:(rank+1)*512])
        return ((0xffffffff-keys.topk(512,dim=-1).values)&0xffffffff).sort(dim=-1).values.int()
    def ten(double,delay=False,core=False):
        for i in range(10):
            slot=i&1
            if delay and ((i+1)&1)==rank:torch.cuda._sleep(64000 if i in (0,5) else 12000)
            target=fast.local[slot] if double else slow
            if core:
                d.score('S',-1)
                d.select('S',target)
            else:target.copy_(inputs[i])
            if double:fast.merge(slot,outputs[i])
            else:old(outputs[i])
    ref=new_data(0)
    for db in (False,True):
        ten(db)
        equality(outputs,ref,'pre-graph exchange')
    checks=0
    for db in (False,True):
        graph=capture(rank,lambda:ten(db,delay=True))
        for epoch in range(32):
            ref=new_data(epoch)
            graph.replay()
            equality(outputs,ref,'delayed exchange '+str((db,epoch)))
            checks+=ref.numel()
    report={'test':9,'rank':rank,'checks':{'stress_epochs_per_variant':32,'checks':checks,'differences':0},'cases':[]}
    d.inputs(524288,False)
    for db in [False,True]:ten(db,core=True)
    variants={'h10_join':(False,False),'h11_join':(True,False),'h10_select':(False,True),'h11_select':(True,True)}
    graphs={name:capture(rank,lambda:ten(db,core=full)) for name,(db,full) in variants.items()}
    for length in (256,512):
        d.inputs(length*1024-3,True)
        d.score('S',-1)
        oracle=d.distributed_output('S')
        ref=new_data(length)
        for tag,g in graphs.items():
            g.replay()
            equality(outputs,ref if tag.endswith('_join') else oracle.expand_as(outputs),'graph test 9 '+tag)
        ops={n:g.replay for n,g in graphs.items()}
        for _ in range(20):
            for f in ops.values():f()
        report['cases'].append(dict(case=f'{length}S',k=length,graph='S',layers=10,timings=timing(rank,ops,args,repeat=3)))
    dump_result(rank,args,9,report)

def do11(rank,args):
    score=bind(SRC/'.build/libprefill.so','run_prefill',5,6)
    pick=bind(SRC/'pre9.so','pre9',3,3)
    p6=bind(LAB/'libqsa10.so','pre10',7,5)
    report={'test':11,'rank':rank,'cases':[],'checks':{'ids':0,'score_replay_bits':0,'diff':0}}
    for width in (32768,65536,131072):
        R=(64*1024**2)//(4*width)
        page=576;pages=(width+page-1)//page
        q=torch.randn((R,4,128),dtype=torch.float16,device='cuda')
        k=torch.randn((pages,page,1,128),dtype=q.dtype,device='cuda')
        t=torch.randperm(pages,dtype=torch.int32,device='cuda').view(1,-1)
        v=width-(torch.arange(R,0,-1,dtype=torch.int32,device='cuda')//4)
        z=torch.full((R,width),-1.,device='cuda',dtype=torch.float32)
        ref=torch.empty((R,512),dtype=torch.int32,device='cuda')
        got=torch.empty_like(ref)
        meta=torch.empty((R,4),device='cuda',dtype=torch.int32)
        m=torch.empty((R*1044,),device='cuda',dtype=torch.uint8)
        m1=m[:R*16].view(torch.int32).view(R,4)
        def full():
            issue(score,q,k,t,v,z,R,width,k.stride(0),page,1,2)
            issue(pick,z,v,ref,R,width,1)
        def p6full():
            issue(p6,q,k,t,v,z,got,meta,R,width,k.stride(0),page,2)
        def compact():
            assert h11qsa.compact(q,k,t,v,z,got,m,2)
        def inspect(label):
            full()
            gold=z.clone()
            p6full()
            equality(ref,got,'old p6 '+label)
            compact()
            equality(ref,got,'H11 '+label)
            equality(meta[:,:3].view(torch.int32),m1[:,:3].view(torch.int32),'metadata '+label)
            bad=(m1[:,1]<512)|(m1[:,1]>2048)|(m1[:,2]!=0)
            n=int(bad.sum())
            assert n==int(m1[0,3])
            expanded=int(meta[:,3].sum())*16
            assert expanded==int(bad.view(-1,16).any(1).sum())*16
            rows=bad.nonzero().view(-1)
            visible_bits=0
            if n:
                orig=m[R*16:R*20].view(torch.int32)[:n].long().sort().values
                equality(orig,rows,'compact row map')
                visible=torch.arange(width,device='cuda')[None,:]<v[rows,None]
                equality(z[rows][visible].view(torch.int32),gold[rows][visible].view(torch.int32),'FP32 replay '+label)
                visible_bits=int(visible.sum())
            report['checks']['ids']+=2*ref.numel()
            report['checks']['score_replay_bits']+=visible_bits
            return {'under':int((m1[:,1]<512).sum()),'over':int((m1[:,1]>2048).sum()),'bad':n,
                    'replayed_H10_P6':expanded,'replayed_H11':(n+15)//16*16}
        profiles=(('normal','local','spread','cluster') if args.profile11=='local' else ('normal','mixed','high'))
        for scenario in profiles:
            if scenario in ('local','spread','cluster'):
                # The H10 P6 run reported 78765/2280960 failing rows and
                # 454368/2280960 rows in failing 16-row tiles. Match both
                # frequencies as closely as this single-pitch batch allows.
                # All other rows are blind to the one controlled feature.
                q.normal_()
                k.normal_()
                q[:,:,0]=0
                k[:,:,:,0]=0
                nbad=round(R*78765/2280960)
                ntiles=round(R*454368/(2280960*16))
                if scenario=='spread':ntiles=min(nbad,R//16)
                if scenario=='cluster':ntiles=(nbad+15)//16
                # Rank-specific offset but identical histogram of failures.
                groups=[(i*(R//16)//ntiles+rank)%(R//16) for i in range(ntiles)]
                bad=[16*groups[i%ntiles]+i//ntiles for i in range(nbad)]
                assert len(set(bad))==nbad and max(bad)<R
                q[bad]=0
                q[bad[::2],:,0]=1
                # Only the deliberately chosen query rows see the anchors,
                # all other rows have identically zero coefficient there.
                blocks=sorted({(width-(R-(r//16)*16)//4)//64 for r in bad[::2]})
                x=sorted({((2*j+1)*nt//128)*64+off for nt in blocks for j in range(64) for off in range(3)})
                assert 128<=len(x)<512
                x=torch.tensor(x,dtype=torch.int64,device='cuda')
                k[t[0,x//page].long(),x%page,0,0]=9
            elif scenario!='normal':
                # Sparse high-scoring anchors deliberately placed in every sampled
                # key tile. Only the chosen query rows respond strongly to them.
                q.normal_()
                k.normal_()
                step=31 if scenario=='mixed' else 6
                q[::step].fill_(1)
                q[step::2*step].zero_()
                tiles=int(v[0])//64
                x=torch.tensor([((2*i+1)*tiles//128)*64 for i in range(64)],device='cuda')
                # Fill 3 entries per tile to force under-selection even at width 32768.
                x=(x[:,None]+torch.arange(3,device='cuda')[None,:]).reshape(-1)
                k[t[0,x//page].long(),x%page,0,:]=9
            stats=inspect(scenario)
            if scenario!='normal':assert stats['under'] and stats['over'],stats
            if scenario in ('local','spread','cluster'):
                stats.update(target_bad=nbad,target_touched_rows=ntiles*16)
            ops={'h10_exact':full,'h10_p6':p6full,'h11_compact':compact}
            # Eager execution matches the engine's prefill path. No conversion
            # to graphs, and no host reads or diagnostics inside timed loops.
            entry=dict(case=f'{width}-{scenario}',width=width,rows=R,diagnostics=stats,
                       timings=timing(rank,ops,args,repeat=3))
            report['cases'].append(entry)
        q.fill_(1)
        k.fill_(.25)
        inspect('all_equal')
        q.zero_()
        v[:16]=v.new_tensor([0,1,3,4,5,511,512,513,575,576,577,2047,2048,2049,4095,4096])
        inspect('zeros_partial')
    dump_result(rank,args,11,report)

def worker(rank,args,init):
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability()==(7,5)
    name=torch.cuda.get_device_name()
    assert '2080 Ti' in name,name
    dist.init_process_group('nccl',init_method=init,rank=rank,world_size=2,timeout=datetime.timedelta(seconds=100))
    print('Rank',rank,name,flush=True)
    try:
        with torch.cuda.stream(torch.cuda.Stream(device=rank)):
            for idx in args.test:
                torch.manual_seed(11242+idx)
                if idx==11:torch.manual_seed(11242+idx+rank)
                {8:do8,9:do9,11:do11}[idx](rank,args)
                sync(rank)
    finally:
        dist.destroy_process_group()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',type=int,nargs='+',choices=(8,9,11),default=[8,9,11])
    parser.add_argument('--rounds',type=int,default=19)
    parser.add_argument('--profile11',choices=('stress','local'),default='stress')
    parser.add_argument('--output',type=Path,default=HERE/'results')
    args=parser.parse_args()
    args.output=args.output.resolve()
    args.output.mkdir(parents=True,exist_ok=True)
    assert args.rounds>=3
    assert torch.cuda.device_count()==2
    import torch.multiprocessing as mp
    start=time.monotonic()
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        mp.spawn(worker,nprocs=2,args=(args,(Path(tmp)/'nccl.init').as_uri()),join=True)
    print('elapsed_seconds',round(time.monotonic()-start,2))
if __name__=='__main__':main()
