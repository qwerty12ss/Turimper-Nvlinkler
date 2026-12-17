"""Bitwise and event-time sweeps. Use gate.py via micro.sh raw."""
from pathlib import Path
import tempfile,hashlib,os,sys,inspect,subprocess,csv,math,textwrap,json,random,statistics as st
D=Path(__file__).resolve().parent
T=D.parent/'tuned'
sys.path.insert(0,str(T))
import bench
TRIALS=13
REPLAYS=32
OPTIONS={'qk':12,'pv':8,'end':6}
def run(ref):
    import torch,datt12,lens15
    assert torch.cuda.device_count()==2
    src=inspect.getsource(bench.run)
    decl=textwrap.dedent(src[src.index('    class Item:'):src.index('    rows=[];times=[]')])
    tools=locals().copy()
    tools.update(PAGES=2304,i32=torch.int32,dt32=torch.float32,dt16=torch.float16,math=math)
    exec(decl,tools)
    Item=tools['Item']
    def prepare(rank):
        torch.cuda.manual_seed(3661+rank)
        kv=torch.empty_strided((284,5,2304,1,256),(6635520,589824,256,256,1),device='cuda',dtype=torch.float16)
        parts=[]
        for i in range(5):
            x=Item(7,256,1024)
            x.k=kv[:,i,:,:,:128];x.v=kv[:,i,:,:,128:]
            x.k.normal_();x.v.normal_()
            x.table.random_(0,284)
            x.bind([131072,262147,524290,131077,524296][i],8)
            parts.append(x)
        return parts
    def reference_end(x,y,o,m,s):
        ref.reduce_segments[(8,8)](y,o,m,s,x.lens,1,8,1.,y.stride(0),y.stride(1),
                                x.table.stride(0),16,128,128,x.starts,2,16,False,ACTIVE_WINDOW_SIZE=2048)
    def pair(x,qv,pv):
        o,m,s,_=x.alt
        lens15.launch(qv,pv,x.q,x.k,x.v,x.table,x.lens,x.starts,o,m,s,x.buf,x.gain)
    def finish(x,ev):
        o,m,s,y=x.alt
        if ev:lens15.end(ev,y,o,m,s,x.lens,x.starts)
        else:reference_end(x,y,o,m,s)
    def block(x,qv,pv,ev):
        pair(x,qv,pv)
        finish(x,ev)
    def execute(parts,stage,v):
        for x in parts:
            if stage=='qk':pair(x,v,-1)
            elif stage=='pv':pair(x,-1,v)
            elif stage=='end':finish(x,v)
            elif v==0:x.call(22)
            else:block(x,*v)
    def capture(parts,stream,stage,v):
        for _ in range(3):execute(parts,stage,v)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):execute(parts,stage,v)
        for _ in range(2):g.replay()
        return g
    timing=[];summary=[];checks=[]
    def measure(parts,rank,stream,stage,options,errors,rounds=TRIALS):
        rng=random.Random(8012+rank)
        # Fill exactly the state used by an isolated PV or end stage.
        execute(parts,'full',0)
        graphs={v:capture(parts,stream,stage,v) for v in [0,*options]}
        pairs={v:[] for v in options}
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        for i in range(rounds):
            order=options.copy()
            rng.shuffle(order)
            for v in order:
                row={}
                for j in ([v,0] if rng.randrange(2) else [0,v]):
                    g=graphs[j]
                    for _ in range(3):g.replay()
                    start.record(stream)
                    for _ in range(REPLAYS):g.replay()
                    end.record(stream)
                    end.synchronize()
                    row[j]=start.elapsed_time(end)*1e3/REPLAYS
                pairs[v].append((row[0],row[v]))
                timing.append(dict(gpu=rank+3,stage=stage,variant=v,trial=i,base_us=row[0],new_us=row[v]))
        for v in options:
            data=pairs[v]
            gains=[a-b for a,b in data]
            summary.append(dict(gpu=rank+3,stage=stage,variant=v,bitdiff=errors[v],
                base_us=st.median(a for a,b in data),new_us=st.median(b for a,b in data),
                saving_us=st.median(gains),wins=sum(g>0 for g in gains),pairs=rounds))
        print('lens15',stage,rank+3,[(r['variant'],r['bitdiff'],round(r['saving_us'],2),r['wins'])
               for r in summary if r['gpu']==rank+3 and r['stage']==stage],flush=True)
    def diff(a,b):
        ty=torch.int16 if a.dtype==torch.float16 else torch.int32
        return (a.view(ty)!=b.view(ty)).sum()
    def compare(x):
        return torch.stack([diff(a,b) for a,b in zip(x.ref,x.alt)])
    def verify(parts,rank):
        errors={stage:torch.zeros(n+1,device='cuda',dtype=torch.int64) for stage,n in OPTIONS.items()}
        cases=[(n+u,8) for n in (131072,262144,524288,2304,2048,2304*113)
               for u in (-15,-7,-1,0,1,3,7,9,15)]
        cases+=[(n,min(n,k)) for n in (0,1,7,8,15,16,17,255,256,257,2303,2304,2305,524288) for k in (0,3,8)]
        filled=0
        for i,(n,qs) in enumerate(cases):
            x=parts[i%5]
            x.q.normal_().mul_(2.**(i%13-8))
            x.bind(n,qs)
            x.table.random_(0,284)
            for a in x.ref:a.fill_(37.)
            x.call(-1)
            for stage in ['qk','pv']:
                for v in range(OPTIONS[stage]+1):
                    for a in x.alt:a.fill_(37.)
                    block(x,v if stage=='qk' else 0,v if stage=='pv' else 0,0)
                    errors[stage][v]+=compare(x).sum()
            for a,b in zip(x.ref[:3],x.alt[:3]):b.copy_(a)
            for v in range(1,OPTIONS['end']+1):
                x.alt[3].fill_(37.)
                finish(x,v)
                errors['end'][v]+=diff(x.ref[3],x.alt[3])
            filled+=1
        # The denominator can differ by one ULP on neighboring lanes.
        # Probe cancellation, repeated maxima, stale scratch, zeros and masked values
        # independently of the QK and PV distributions.
        x=parts[0]
        o,m,s,y=x.alt
        yc=x.ref[-1]
        for i in range(256):
            x.bind((524293,131072,257,2048,129,524288)[i%6],8)
            o.normal_().mul_(2.**(i%20-10))
            s.uniform_(.01,160.)
            m.uniform_(-20.,20.)
            if i%7==0:m.zero_()
            if i%13==0:s[:,:,3::4].zero_()
            if i%17==0:m[:,0].fill_(float('-inf'))
            if i%19==0:
                m[:,:,0]=2.;m[:,:,1:]=-200.
            if i%11==0:m[:,:,::5].fill_(float('-inf'));o[:,:,::5].fill_(float('nan'))
            reference_end(x,yc,o,m,s)
            for v in range(1,OPTIONS['end']+1):
                finish(x,v)
                errors['end'][v]+=diff(yc,y)
        out={stage:err.tolist() for stage,err in errors.items()}
        assert out['qk'][0]==out['pv'][0]==0,('control bit mismatch',out)
        print('lens15 stage correctness',rank+3,filled,'plus 256 end inputs',out,flush=True)
        for i,x in enumerate(parts):
            x.bind([131072,262147,524290,131077,524296][i],8)
            x.q.normal_();x.table.random_(0,284)
        return out
    def stress(parts,rank,stream,chosen):
        x=parts[0]
        positions=[n+i for n in (131072,262144,524288) for i in range(16)]
        positions.extend([n+i for n in (1152,2048,2304,4608,2304*113,2304*227) for i in range(-16,17)])
        positions.extend(range(0,104))
        positions.extend([n*2304+v for n in range(8,234) for v in (0,-1,96)])
        positions.extend([n+i for n in (2048,2304,131072,262144,524288) for i in range(-16,17) for _ in range(9)])
        forced=len(positions)-5*33*9
        def qsize(j,n):return min(8,n) if j<forced and j%5 else min((j if j<forced else j-forced)%9,n)
        def runpair():
            for a in x.ref+x.alt:a.fill_(37.)
            x.call(-1)
            block(x,*chosen)
            return compare(x)
        for _ in range(3):runpair()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g,stream=stream):err=runpair()
        results=torch.empty((len(positions),4),dtype=torch.int64,device='cuda')
        for j,n in enumerate(positions):
            x.bind(n,qsize(j,n));x.table.random_(0,284)
            x.q.normal_().mul_(2.**(j%18-12))
            if j%19==0:x.q.zero_()
            if j%47==0:
                x.table[:,1::2].fill_(283);x.table[:,::2].fill_(0)
                for t in (0,283):
                    x.k[t].normal_().mul_(2.**(j%6-3))
                    x.v[t].normal_().mul_(2.**(j%10-5))
            g.replay();results[j].copy_(err)
        data=results.cpu().tolist()
        for j,(n,row) in enumerate(zip(positions,data)):
            checks.append(dict(gpu=rank+3,seq=n,qsize=qsize(j,n),partial=row[0],maxima=row[1],denom=row[2],output=row[3]))
        total=sum(sum(row) for row in data)
        print('lens15 stress',rank+3,len(positions),chosen,'errors',total,flush=True)
        x.q.normal_();x.bind(131072,8);x.table.random_(0,284)
        return total
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            parts=prepare(rank)
            errors=verify(parts,rank)
            for stage,n in OPTIONS.items():
                measure(parts,rank,stream,stage,list(range(1,n+1)),errors[stage])
            del parts
    chosen=[]
    for stage,n in OPTIONS.items():
        valid=[(.45,0)]
        for v in range(1,n+1):
            rows=[r for r in summary if r['stage']==stage and r['variant']==v]
            if len(rows)==2 and all(r['bitdiff']==0 and r['wins']>=10 for r in rows):
                valid.append((min(r['saving_us'] for r in rows),v))
        chosen.append(max(valid)[1])
    chosen=tuple(chosen)
    bench.csvsave(D/'summary.csv',summary);bench.csvsave(D/'timings.csv',timing)
    assert any(chosen),'no isolated gain exceeded the admission threshold'
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            parts=prepare(rank)
            total=stress(parts,rank,stream,chosen)
            measure(parts,rank,stream,'full',[chosen],{chosen:total},21)
            del parts
    bench.csvsave(D/'summary.csv',summary);bench.csvsave(D/'timings.csv',timing)
    bench.csvsave(D/'stress.csv',checks)
    assert sum(r['partial']+r['maxima']+r['denom']+r['output'] for r in checks)==0
    (D/'choice.json').write_text(json.dumps(chosen))
    actual=[D/n for n in ('lens15.cu','lens15.py','liblens15.so','build.sh','benchlens.py',
                          'summary.csv','timings.csv','stress.csv','choice.json')]
    actual.extend([T/n for n in ('datt12.cu','datt12.py','libdatt12.so','bench.py')])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in actual},indent=2))
    print('H12Lens15 PASS',flush=True)

if __name__=='__main__':
    os.umask(0o077)
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    assert not (D/'verified.json').exists()
    with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
        os.environ.update(TRITON_CACHE_DIR=td,CUDA_CACHE_PATH=td,TMPDIR=td)
        run(bench.module(Path(td),bench.source()))
