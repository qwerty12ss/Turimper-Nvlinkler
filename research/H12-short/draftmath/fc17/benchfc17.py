"""Two-rank TP2 DFlash FC trial. Run only via the lab gate."""
from pathlib import Path
import csv,datetime,hashlib,json,os,random,statistics as st,subprocess,sys,tempfile,time
D=Path(__file__).resolve().parent
P=D.parent/'p13';L=D.parent/'lane14'
sys.path[:0]=[str(D.parent/'fc16'),str(P),str(L),str(D.parent)]
import bench,bench13
R5=bench.LAB.parent/'tp2-H12-round5-engine-1216'
R4=bench.LAB.parent/'tp2-H12-round4-engine-1216'
E=R5 if (R5/'stage13.choice').is_file() else R4
RNG=4371901
PAIRS=17
REPEATS=48
CHANGES=96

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
    
    from vllm.utils.torch_utils import current_stream
    import fc16,p13,lane14,fc17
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
        assert not ca.disabled and not ca.mnnvl_multicast_ptr
        side=torch.cuda.Stream(device=device)
        basis=control(E)
        assert share(basis)==[basis,basis]
        w=bench13.weight('fc',0,rank)
        z=p13.pack(w)
        x=torch.empty((8,10240),device=device,dtype=torch.float16)
        gen=torch.Generator(device=device).manual_seed(RNG)
        assert ca.should_custom_all_gather(x) and ca.should_custom_all_gather(x.new_empty((8,1024)))
        segments=torch.cuda.memory_snapshot()
        assert any(z.get('is_expandable') and z['address']<=x.data_ptr()<z['address']+z['total_size']
                   for z in segments), 'FC activation not allocated through expandable_segments'
        modes=[-1,0,1,2,3,4,5,6,7,8]
        def fill(i,kind):
            x.normal_(generator=gen).mul_(2.**((i%21)-16))
            if kind==0 and i==0:x.zero_()
            if kind==2:x.zero_()
            if rank and kind:
                q=x.view(torch.int16).view(-1)
                j=(i*1281+31)%x.numel()
                if kind==1:
                    x.mul_(2.)
                    q[j].bitwise_xor_(1)
                elif kind==2:
                    # Signed zeros must be detected even when numerically equal.
                    q[-1 if i&2 else 0]=-32768
                elif kind==3:
                    q[j].bitwise_xor_(1)
                else:
                    q[(i%32)*2560:(i%32+1)*2560].bitwise_xor_(1)
        def run(m):
            if m==-1:
                if basis[0]=='p13':return p13.launch(basis[1],x,z),None
                return lane14.launch(basis[1],x,z,False),None
            return fc17.apply(m,x,z,rank,ca,side)
        fill(2,0)
        for rep in range(3):
            for m in modes:run(m)
        stream.synchronize()
        dist.barrier()
        graphs={};out={}
        with ca.capture():
            for m in modes:
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):out[m]=run(m)
                graphs[m]=graph
        for g in graphs.values():g.replay()
        stream.synchronize()
        dist.barrier()
        err={m:torch.zeros(3,dtype=torch.int64,device=device) for m in modes}
        for i in range(CHANGES):
            k=(0 if i%2==0 else (i//2)%4+1)
            fill(i,k)
            gold=torch.nn.functional.linear(x,w)
            for m,g in graphs.items():
                g.replay()
                y,flags=out[m]
                err[m][int(k>0)]+=(y.view(torch.int16)!=gold.view(torch.int16)).sum()
                if flags is not None:
                    err[m][2]+=((flags.sum()>0)!=(k>0)).long()
        errors={str(m):v.tolist() for m,v in err.items()}
        data=share(errors)
        print('fc17 checks',rank,'[equal,distinct,flags]',errors,flush=True)
        assert all(not sum(r['-1']) for r in data), 'control disagreement'
        valid=[m for m in modes if all(sum(r[str(m)])==0 for r in data)]
        assert len(valid)>=2
        for _ in range(32):
            for m in valid:graphs[m].replay()
        stream.synchronize()
        dist.barrier()
        randomizer=random.Random(RNG)
        measured={}
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record(stream);end.record(stream);end.synchronize()
        for kind,name,rounds in [(0,'equal',PAIRS),(1,'distinct',9)]:
            times={m:[] for m in valid}
            order=valid.copy()
            for i in range(rounds):
                randomizer.shuffle(order)
                fill(i+1,kind)
                for m in order:
                    graph=graphs[m]
                    stream.synchronize()
                    dist.barrier()
                    for _ in range(6):graph.replay()
                    begin.record(stream)
                    for _ in range(REPEATS):graph.replay()
                    end.record(stream)
                    end.synchronize()
                    times[m].append(1000.*begin.elapsed_time(end)/REPEATS)
            measured[name]=times
        stream.synchronize()
        dist.barrier()
        (root/f'rank{rank}.json').write_text(json.dumps(
            dict(times=measured,errors=errors,baseline=basis)))
        del graphs,out,g,graph
        dist.barrier()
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
            limit=time.monotonic()+115
            while time.monotonic()<limit:
                rc=[c.poll() for c in children]
                if all(x==0 for x in rc):break
                if any(x not in (0,None) for x in rc):raise RuntimeError(('worker failed',rc))
                time.sleep(.15)
            else:raise TimeoutError('fc17 exceeded 115 s')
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
        for phase in ('equal','distinct'):
            a,b=[d['times'][phase] for d in data]
            times=(data[rank]['times'][phase] if rank<2 else
                {m:list(map(max,a[m],b[m])) for m in a})
            for m,ts in times.items():
                if m=='-1':continue
                gains=[a-b for a,b in zip(times['-1'],ts)]
                for i,(before,after) in enumerate(zip(times['-1'],ts)):
                    raw.append(dict(rank=rank,phase=phase,variant=m,trial=i,before=before,after=after))
                errors=data[min(rank,1)]['errors'][m]
                r=dict(rank=rank if rank<2 else 'max',phase=phase,variant=m,
                       reference_us=st.median(times['-1']),candidate_us=st.median(ts),
                       saving_us=st.median(gains),wins=sum(x>0 for x in gains),pairs=len(gains),
                       compared=CHANGES*8*2048,bitdiff_same=errors[0],bitdiff_distinct=errors[1],wrong_flags=errors[2])
                rows.append(r)
                if rank==2:print('fc17',phase,m,round(r['reference_us'],3),round(r['candidate_us'],3),
                                 'gain',round(r['saving_us'],3),r['wins'],flush=True)
    for m in data[0]['times']['equal']:
        if m=='-1':continue
        group=[r for r in rows if r['variant']==m]
        equal=[r for r in group if r['phase']=='equal']
        different=[r for r in group if r['phase']=='distinct']
        if len(equal)!=3 or len(different)!=3:continue
        if not all(r['bitdiff_same']==r['bitdiff_distinct']==r['wrong_flags']==0 for r in group):continue
        if not all(r['wins']>=14 and r['saving_us']>=2.0 for r in equal):continue
        gain=min(r['saving_us'] for r in equal)
        penalty=max(0.,max(-r['saving_us'] for r in different))
        threshold=gain/(gain+penalty)
        accepted.append((gain,threshold,int(m)))
    choice=None
    if accepted:
        gain,threshold,v=max(accepted)
        choice=dict(variant=v,worst_rank_gain=gain,break_even_mismatch=threshold)
    (D/'choice.json').write_text(json.dumps(choice))
    bench.csvsave(D/'summary.csv',rows)
    bench.csvsave(D/'timings.csv',raw)
    (D/'detail.json').write_text(json.dumps(data,indent=2))
    files=[D/n for n in ('fc17.py','fc17.cu','benchfc17.py','libfc17.so','build.sh','summary.csv','detail.json','choice.json')]
    files.extend([P/n for n in ('p13.py','p13.cu','libp13.so','bench13.py')])
    files.extend([L/n for n in ('lane14.py','lane14.cu','liblane14.so')])
    files.extend([D.parent/'fc16'/n for n in ('fc16.py','fc16.cu','libfc16.so')])
    (D/'verified.json').write_text(json.dumps(
        {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2))
    print('H12FC17 FINISHED',choice,flush=True)

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='worker':worker(int(sys.argv[2]),Path(sys.argv[3]))
    else:main()
