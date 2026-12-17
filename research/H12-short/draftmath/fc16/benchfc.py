"""Two-rank TP2 DFlash FC trial. Run only via the lab gate."""
from pathlib import Path
import csv,datetime,hashlib,json,os,random,statistics as st,subprocess,sys,tempfile,time
D=Path(__file__).resolve().parent
P=D.parent/'p13';L=D.parent/'lane14'
sys.path[:0]=[str(P),str(L),str(D.parent)]
import bench,bench13
R5=bench.LAB.parent/'tp2-H12-round5-engine-1216'
R4=bench.LAB.parent/'tp2-H12-round4-engine-1216'
E=R5 if (R5/'stage13.choice').is_file() else R4
RNG=4371901
PAIRS=17
REPEATS=80
CHANGES=48

def control(e):
    variants=json.loads((e/'stage13.choice').read_text())
    lane=json.loads((e/'lane14.choice').read_text()) if (e/'lane14.choice').is_file() else {}
    if 'fc' in lane:return ['lane14',lane['fc']]
    return ['p13',variants['fc']]

def worker(rank,root):
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',LOCAL_WORLD_SIZE='2',
                      OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    # Match the serving allocator. VMM-backed addresses must never be
    # directly exported with cudaIpcGetMemHandle in custom AllReduce.
    os.environ.pop('PYTORCH_ALLOC_CONF',None)
    os.environ.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True,large_segment_size_mb:12,pinned_max_round_threshold_mb:128')
    import torch,torch.distributed as dist
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    assert torch.cuda.get_device_capability(rank)==(7,5)
    device=torch.device('cuda',rank)
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.utils.torch_utils import current_stream
    import fc16,p13,lane14
    dist.init_process_group('gloo',rank=rank,world_size=2,init_method=(root/'gloo').as_uri(),
                            timeout=datetime.timedelta(seconds=55))
    stream=torch.cuda.Stream(device=device)
    torch.cuda.set_stream(stream)
    assert current_stream().cuda_stream==stream.cuda_stream
    def share(value):
        data=[None,None]
        dist.all_gather_object(data,value)
        return data
    with torch.no_grad():
        ca=CustomAllreduce(group=dist.group.WORLD,device=device)
        nccl=PyNcclCommunicator(group=dist.group.WORLD,device=device)
        assert not nccl.disabled
        w=bench13.weight('fc',0,rank)
        z=p13.pack(w)
        x=torch.empty((16,10240),device=device,dtype=torch.float16)
        segments=torch.cuda.memory_snapshot()
        assert any(z.get('is_expandable') and z['address']<=x.data_ptr()<z['address']+z['total_size']
                   for z in segments), 'FC activation not allocated through expandable_segments'
        gen=torch.Generator(device=device).manual_seed(RNG)
        def fill(i):
            x.normal_(generator=gen).mul_(2.**((i%21)-16))
            if i>=CHANGES//2:x.mul_(rank+1.)
            if i==0:x.zero_()
            if i==1:x.fill_(-0.)
            if i==2:x.fill_(2.**-23)
        def diff(a,b):
            return (a.view(torch.int16)!=b.view(torch.int16)).sum()
        fill(1)
        links=['nccl']
        if not ca.disabled and ca.should_custom_all_gather(x[:8]):links.append('ca')
        allowed=share(links)
        assert allowed[0]==allowed[1]
        baseline=control(E)
        def base():
            family,v=baseline
            if family=='p13':return p13.launch(v,x[:8],z)
            return lane14.launch(v,x[:8],z,False)
        def elapsed(g,reps=REPEATS):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            for _ in range(5):g.replay()
            a.record(stream)
            for _ in range(reps):g.replay()
            b.record(stream)
            b.synchronize()
            return 1000.*a.elapsed_time(b)/reps
        def screen(rows):
            graphs={};outs={}
            for j in range(12):
                for _ in range(2):fc16.local(x[:rows],z,rank,j)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):outs[j]=fc16.local(x[:rows],z,rank,j)
                graphs[j]=g
            bad=torch.zeros(12,dtype=torch.int64,device=device)
            for i in range(32):
                fill(i)
                gold=torch.cat([torch.nn.functional.linear(t,w) for t in x[:rows].split(8)],dim=0)
                for j,g in graphs.items():
                    g.replay()
                    bad[j]+=diff(outs[j],gold[:,rank*1024:(rank+1)*1024])
            host=bad.cpu().tolist()
            times={j:[] for j in graphs}
            order=list(graphs)
            rng=random.Random(RNG)
            for _ in range(7):
                rng.shuffle(order)
                for j in order:times[j].append(elapsed(graphs[j],48))
            return [(host[j],st.median(times[j])) for j in range(12)]
        candidates=[]
        local={}
        for rows in [8,16]:
            data=share(screen(rows))
            local[str(rows)]=data[rank]
            good=[(max(a[1],b[1]),j) for j,(a,b) in enumerate(zip(*data)) if a[0]==b[0]==0]
            print('fc16 local',rank,rows,'fastest',sorted(good)[:3],flush=True)
            assert good
            for us,j in sorted(good)[:2]:
                for incoming in (['same'] if rows==8 else links):
                    for outgoing in links:candidates.append((j,incoming,outgoing))
        modes={'ref':None,**{f'{j}_{a}_{b}':(j,a,b) for j,a,b in candidates}}
        def run(m):
            if m=='ref':return base()
            return fc16.execute(x[:8],z,rank,*modes[m],ca,nccl)
        graphs={};outputs={}
        fill(3)
        for _ in range(2):
            for m in modes:run(m)
        stream.synchronize()
        dist.barrier()
        for m in modes:
            g=torch.cuda.CUDAGraph()
            with ca.capture():
                with torch.cuda.graph(g,stream=stream):outputs[m]=run(m)
            graphs[m]=g
            g.replay()
            stream.synchronize()
            dist.barrier()
        errors={m:torch.zeros(2,dtype=torch.int64,device=device) for m in modes}
        for i in range(CHANGES):
            fill(i)
            gold=torch.nn.functional.linear(x[:8],w)
            for m,g in graphs.items():
                g.replay()
                errors[m][int(i>=CHANGES//2)]+=diff(gold,outputs[m])
        errs={m:r.tolist() for m,r in errors.items()}
        data=share(errs)
        assert all(d['ref']==[0,0] for d in data)
        for d in data:
            for m,v in d.items():
                if '_same_' in m:assert v[1]>0,'negative rank mismatch control did not trigger'
        print('fc16 rank',rank,'errors same/different',errs,flush=True)
        for _ in range(48):
            for g in graphs.values():g.replay()
        randomizer=random.Random(RNG)
        timings={m:[] for m in modes}
        order=list(modes)
        for i in range(PAIRS):
            randomizer.shuffle(order)
            fill(i+1)
            for m in order:
                stream.synchronize()
                dist.barrier()
                timings[m].append(elapsed(graphs[m]))
        stream.synchronize()
        dist.barrier()
        (root/f'rank{rank}.json').write_text(json.dumps(
            dict(times=timings,local=local,errors=errs,baseline=baseline)))
        del graphs,outputs,g
        dist.barrier()
        nccl.destroy()
        ca.close()
    dist.destroy_process_group()

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').count(',')==1
    assert not (D/'verified.json').exists()
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        root=Path(tmp)
        children=[]
        try:
            for rank in [0,1]:
                children.append(subprocess.Popen([sys.executable,'-Bu',__file__,'worker',str(rank),tmp]))
            limit=time.monotonic()+145
            while time.monotonic()<limit:
                rc=[c.poll() for c in children]
                if all(x==0 for x in rc):break
                if any(x not in (0,None) for x in rc):raise RuntimeError(('worker failed',rc))
                time.sleep(.15)
            else:raise TimeoutError('fc16 exceeded 145 s')
        finally:
            for c in children:
                if c.poll() is None:c.terminate()
            for c in children:
                try:c.wait(timeout=2)
                except subprocess.TimeoutExpired:c.kill();c.wait()
        data=[json.loads((root/f'rank{i}.json').read_text()) for i in [0,1]]
    rows=[];raw=[];accepted=[]
    assert data[0]['baseline']==data[1]['baseline']==control(E)
    for rank in [0,1,2]:
        times=(data[rank]['times'] if rank<2 else
            {m:list(map(max,data[0]['times'][m],data[1]['times'][m])) for m in data[0]['times']})
        for i in range(PAIRS):raw.append({'rank':rank,'trial':i,**{m:times[m][i] for m in times}})
        for m,ts in times.items():
            if m=='ref':continue
            gains=[a-b for a,b in zip(times['ref'],ts)]
            r=dict(rank=rank if rank<2 else 'max',variant=m,reference_us=st.median(times['ref']),
                   candidate_us=st.median(ts),saving_us=st.median(gains),wins=sum(x>0 for x in gains),
                   pairs=PAIRS,compared=CHANGES*8*2048,bitdiff_same=data[min(rank,1)]['errors'][m][0],
                   bitdiff_distinct=data[min(rank,1)]['errors'][m][1])
            rows.append(r)
            if rank==2:print('fc16',m,round(r['reference_us'],3),round(r['candidate_us'],3),
                             'gain',round(r['saving_us'],3),r['wins'],flush=True)
    for m in data[0]['times']:
        if m=='ref' or '_same_' in m:continue
        group=[r for r in rows if r['variant']==m]
        if all(r['bitdiff_same']==r['bitdiff_distinct']==0 and r['wins']>=14 and r['saving_us']>1.0
               for r in group):accepted.append((min(r['saving_us'] for r in group),m))
    choice=None
    if accepted:
        _,m=max(accepted)
        j,a,b=m.split('_')
        choice=dict(variant=int(j),input=a,output=b)
    (D/'choice.json').write_text(json.dumps(choice))
    bench.csvsave(D/'summary.csv',rows)
    bench.csvsave(D/'timings.csv',raw)
    (D/'detail.json').write_text(json.dumps(data,indent=2))
    files=[D/n for n in ('fc16.py','fc16.cu','benchfc.py','libfc16.so','build.sh','summary.csv','detail.json','choice.json')]
    files.extend([P/n for n in ('p13.py','p13.cu','libp13.so','bench13.py')])
    files.extend([L/n for n in ('lane14.py','lane14.cu','liblane14.so')])
    (D/'verified.json').write_text(json.dumps(
        {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
    print('H12FC16 FINISHED',choice,flush=True)

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='worker':worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:main()
