"""Two-rank TP microbenchmark. Run only through micro.sh raw and the lab GPU gate."""
from pathlib import Path
import csv,datetime,hashlib,json,os,random,statistics as st,subprocess,sys,tempfile,time
D=Path(__file__).resolve().parent
H11=D.parents[2]/'H11-tests'/'draft'
RNG=7493
PAIRS=21
REPEATS=160
CHANGES=128
NAMES=('adjusted','maximum','payload','local','gathered')


def writecsv(path, rows):
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def worker(rank,root):
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',LOCAL_WORLD_SIZE='2',
                      OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    # Match the serving allocator, unlike the first isolated scale15 screen.
    os.environ.pop('PYTORCH_ALLOC_CONF',None)
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,large_segment_size_mb:12,pinned_max_round_threshold_mb:128')
    import torch,torch.distributed as dist
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability(rank)==(7,5)
    device=torch.device('cuda',rank)
    sys.path.insert(0,str(H11))
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.utils.torch_utils import current_stream
    import scale16,audit
    assert Path(scale16.scale11.__file__).resolve()==H11/'scale11.py'
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=(root/'gloo').as_uri(),
                            timeout=datetime.timedelta(seconds=45))
    stream=torch.cuda.Stream(device=device)
    torch.cuda.set_stream(stream)
    assert current_stream().cuda_stream==stream.cuda_stream
    with torch.no_grad():
        ca=CustomAllreduce(group=dist.group.WORLD,device=device)
        nccl=PyNcclCommunicator(group=dist.group.WORLD,device=device)
        assert not nccl.disabled and not ca.disabled, 'device communicators unavailable'
        modes=['ref']
        if ca.should_custom_all_gather(torch.empty(8,dtype=torch.float32,device=device)):modes.append('cag')
        assert not ca.mnnvl_multicast_ptr
        same=[None,None]
        dist.all_gather_object(same,modes)
        assert len(modes)>1 and same[0]==same[1]
        print('scale16 rank',rank,'modes',modes,'connected',ca.fully_connected,flush=True)
        generator=torch.Generator(device=device).manual_seed(RNG+rank)
        source=torch.empty((5,8,6144),device=device,dtype=torch.float16)
        bounds=[1.46,7.15,3.8,2.52,25.9]
        def fill(i):
            # Include identical, opposite and mixed local maxima on the two ranks.
            if i==0:source.zero_()
            else:
                x=torch.randn(source.shape,generator=generator,device=device,dtype=torch.float32)
                t=torch.arange(40,device=device,dtype=torch.float32).reshape(5,8,1)
                shift=((t+i+rank*(5+i%4))%12)-8
                if i%7==0:shift.fill_(2 if rank==(i//7)%2 else -8)
                source.copy_(x*torch.exp2(shift))
        def run(mode):
            return [scale16.operation(source[l],b,16376.,mode,rank,ca,nccl)
                    for l,b in enumerate(bounds)]
        fill(1)
        for i in range(4):
            for m in modes:
                out=run(m)
                assert all(x[0].shape==(8,3072) for x in out)
        stream.synchronize()
        dist.barrier()
        graphs={}
        outputs={}
        # Mirror R and P graph capture under a single CA registration context.
        # Neither path calls CustomAllreduce.all_reduce on allocator-owned storage.
        with ca.capture():
            for m in modes:
                pool=torch.cuda.graph_pool_handle()
                for arm in (0,1):
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream,pool=pool):
                        outputs[m,arm]=run(m)
                    graphs[m,arm]=g
        for g in graphs.values():g.replay()
        stream.synchronize()
        dist.barrier()
        statuses=[audit.status(outputs['cag',arm][0][3]) for arm in (0,1)]
        print('scale16 IPC status only',rank,statuses,flush=True)
        assert all(s['expandable'] and not s['legacy_export_status'] for s in statuses)
        def flatten(m,arm):
            return [torch.stack(vals) for vals in zip(*outputs[m,arm])]
        compared=[0]*5
        errors={m:torch.zeros(5,device=device,dtype=torch.int64) for m in modes[1:]}
        checks=torch.zeros(4,device=device,dtype=torch.int64)
        for i in range(CHANGES):
            fill(i)
            arm=i%2
            for m in modes:graphs[m,arm].replay()
            ref=flatten('ref',arm)
            pair=ref[4].view(5,2,8)
            checks[0]+=(pair[:,0]>pair[:,1]).sum()
            checks[1]+=(pair[:,1]>pair[:,0]).sum()
            checks[2]+=(pair[:,0]==pair[:,1]).sum()
            checks[3]+=(pair.amax(dim=1)!=ref[1]).sum()+(pair[:,rank]!=ref[3]).sum()
            checks[3]+=(~torch.isfinite(ref[0])).sum()
            for k,x in enumerate(ref):compared[k]+=x.numel()
            for m in modes[1:]:
                for k,(x,y) in enumerate(zip(ref,flatten(m,arm))):
                    dtype=torch.int16 if x.dtype==torch.float16 else torch.int32
                    errors[m][k]+=(x.view(dtype)!=y.view(dtype)).sum()
        stream.synchronize()
        checks=checks.tolist()
        errors={m:e.tolist() for m,e in errors.items()}
        for m in modes[1:]:
            print('scale16',rank,m,'counts',compared,'bitdiff',errors[m],'maxima',checks,flush=True)
        info=[None,None]
        dist.all_gather_object(info,(checks,errors))
        assert all(min(c[:3])>0 and c[3]==0 and all(sum(d)==0 for d in e.values()) for c,e in info)
        for _ in range(64):
            for g in graphs.values():g.replay()
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record(stream);end.record(stream);end.synchronize()
        randomizer=random.Random(RNG)
        times={m:[] for m in modes}
        for i in range(PAIRS):
            order=modes.copy()
            randomizer.shuffle(order)
            fill(i+1)
            for m in order:
                graph=graphs[m,i%2]
                stream.synchronize()
                dist.barrier()
                for _ in range(8):graph.replay()
                start.record(stream)
                for _ in range(REPEATS):graph.replay()
                end.record(stream)
                end.synchronize()
                times[m].append(1e3*start.elapsed_time(end)/REPEATS)
        stream.synchronize()
        dist.barrier()
        (root/f'rank{rank}.json').write_text(json.dumps(
            dict(times=times,checks=checks,errors=errors,compared=compared,statuses=statuses)))
        del graphs,outputs,g,graph
        dist.barrier()
        nccl.destroy()
        ca.close()
    dist.destroy_process_group()


def main():
    # Keep both workers in the original gate's process group. If either fails,
    # terminate its peer without leaving a rank blocked in a collective.
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').count(',')==1
    assert not (D/'verified.json').exists()
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        root=Path(tmp)
        children=[]
        try:
            for rank in [0,1]:
                children.append(subprocess.Popen([sys.executable,'-Bu',__file__,'worker',str(rank),tmp]))
            limit=time.monotonic()+110
            while time.monotonic()<limit:
                rc=[c.poll() for c in children]
                if all(x==0 for x in rc):break
                if any(x not in (0,None) for x in rc):raise RuntimeError(('worker failed',rc))
                time.sleep(.15)
            else:raise TimeoutError('scale16 exceeded 110 s')
        finally:
            for c in children:
                if c.poll() is None:c.terminate()
            for c in children:
                try:c.wait(timeout=2)
                except subprocess.TimeoutExpired:c.kill();c.wait()
        data=[json.loads((root/f'rank{i}.json').read_text()) for i in [0,1]]
    rows=[];raw=[]
    for rank in [0,1,2]:
        times=(data[rank]['times'] if rank<2 else
            {m:list(map(max,data[0]['times'][m],data[1]['times'][m])) for m in data[0]['times']})
        for i in range(PAIRS):raw.append({'rank':rank,'trial':i,**{m:times[m][i] for m in times}})
        for m,ts in times.items():
            if m=='ref':continue
            gains=[a-b for a,b in zip(times['ref'],ts)]
            r=dict(rank=rank if rank<2 else 'max',variant=m,reference_us=st.median(times['ref']),
                   candidate_us=st.median(ts),saving_us=st.median(gains),wins=sum(x>0 for x in gains),
                   pairs=PAIRS,compared=sum(data[min(rank,1)]['compared']),bitdiff=0)
            rows.append(r);print(r,flush=True)
    writecsv(D/'summary.csv',rows)
    writecsv(D/'timings.csv',raw)
    (D/'detail.json').write_text(json.dumps(dict(metrics=NAMES,ranks=data),indent=2))
    files=[D/'scale16.py',D/'audit.py',D/'benchscale.py',D/'detail.json',D/'summary.csv',
           H11/'scale11.py',H11/'libscale11.so']
    (D/'verified.json').write_text(json.dumps(
        {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
    print('H12Scale16 PASS',flush=True)


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='worker':worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:main()
