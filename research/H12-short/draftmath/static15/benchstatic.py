"""DFlash SM75 TP2 K7 static projection A/B. Must be called under the lab GPU gate."""
from pathlib import Path
import tempfile,hashlib,os,sys,inspect,subprocess,csv,math,textwrap,json,random,statistics as st
D=Path(__file__).resolve().parent
P=D.parent/'p13';L=D.parent/'lane14'
sys.path[:0]=[str(P),str(L),str(D.parent)]
import bench,bench13
R5=bench.LAB.parent/'tp2-H12-round5-engine-1216'
R4=bench.LAB.parent/'tp2-H12-round4-engine-1216'
E=R5 if (R5/'stage13.choice').is_file() else R4
REPEATS=12

def config(e):
    p=json.loads((e/'stage13.choice').read_text())
    l=json.loads((e/'lane14.choice').read_text()) if (e/'lane14.choice').is_file() else {}
    names=['o','gate_up','down','fc','qkv']
    return {name:['lane14',l[name]] if name in l else ['p13',p[name]] if name in p else ['dense',0] for name in names}

def run():
    import torch,p13,lane14,static15
    import torch.nn.functional as F
    assert torch.cuda.device_count()==2
    selected=config(E)
    print('static15 reference',E.name,selected,flush=True)
    (D/'control.json').write_text(json.dumps(selected,indent=2))
    def diff(a,b):
        return (a.view(torch.int16)!=b.view(torch.int16)).sum()
    def exact(label,x,w):
        return F.linear(x/256. if label=='o' else x,w)
    def base(label,x,w,z):
        name,v=selected[label]
        if name=='lane14':return lane14.launch(v,x,z,label=='o')
        if name=='p13':return p13.launch(v,x/256. if label=='o' else x,z)
        return exact(label,x,w)
    summary=[];timing=[];checks=[]
    def measure(rank,stream,label,seed,stage,options,rounds):
        names=list(options)
        if not names:return []
        n,k=static15.SHAPES[label]
        size=1 if label=='fc' else 5
        w=[bench13.weight(label,i,rank) for i in range(size)]
        z=[p13.pack(a) for a in w]
        x=[torch.empty((8,k),device='cuda',dtype=torch.float16).normal_() for _ in w]
        alternatives={bit:[static15.pack(a,bit) for a in w] for bit in {j>>3 for j in names}}
        bytes0=sum(t.nbytes for t in (w if selected[label][0]=='dense' else z))
        saved={bit:bytes0-sum(t.nbytes for packet in packs for t in packet)
               for bit,packs in alternatives.items()}
        def execute(v):
            if v<0:return [base(label,a,b,c) for a,b,c in zip(x,w,z)]
            return [static15.launch(label,v,a,*q) for a,q in zip(x,alternatives[v>>3])]
        def capture(v):
            for _ in range(2):execute(v)
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream):out=execute(v)
            g.replay()
            return g,out
        graphs={j:capture(j) for j in [-1,*names]}
        def replay(j):
            g,o=graphs[j]
            g.replay()
            return o
        tested=0;fallback=0
        for bit,packets in alternatives.items():
            for a,q in zip(w,packets):
                dense=static15.unpack(*q,bit)
                assert torch.equal(dense.view(torch.int16),a.view(torch.int16))
                for rows in [1,7,9,64]:
                    inp=torch.randn((rows,k),device='cuda',dtype=torch.float16)
                    assert not int(diff(exact(label,inp,a),exact(label,inp,dense)))
                    fallback+=rows*n
        neq=torch.zeros(17,device='cuda',dtype=torch.int64)
        for rep in range(48):
            for i,a in enumerate(x):
                a.normal_().mul_(2.**(((i*3+rep)%28)-21))
                if rep==0:a.zero_()
                if rep==1:a.fill_(1.)
                if rep==2:a.fill_(-0.)
                if rep==3:a.fill_(2.**-23)
            gold=[exact(label,a,b) for a,b in zip(x,w)]
            tested+=8*n*size
            for j in [-1,*names]:
                out=replay(j)
                neq[j]+=sum(diff(a,b) for a,b in zip(out,gold))
        errors=neq.cpu().tolist()
        assert errors[-1]==0,('control changed output',rank,label,errors[-1])
        rng=random.Random(seed)
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        pairs={v:[] for v in names}
        for rep in range(rounds):
            order=names.copy()
            rng.shuffle(order)
            for a in x:a.normal_()
            for v in order:
                row={}
                for j in ([-1,v] if rng.randrange(2) else [v,-1]):
                    g=graphs[j][0]
                    for _ in range(3):g.replay()
                    start.record(stream)
                    for _ in range(REPEATS):g.replay()
                    end.record(stream)
                    end.synchronize()
                    row[j]=start.elapsed_time(end)*1e3/REPEATS
                pairs[v].append((row[-1],row[v]))
                timing.append(dict(gpu=rank+3,stage=stage,label=label,variant=v,trial=rep,base_us=row[-1],new_us=row[v]))
        rows=[]
        for v in names:
            data=pairs[v]
            gains=[a-b for a,b in data]
            rows.append(dict(gpu=rank+3,stage=stage,label=label,variant=v,
                compared=tested,bitdiff=errors[v],fallback=fallback,weight_count=n*k*size,
                saved=saved[v>>3],base_us=st.median(a for a,b in data),new_us=st.median(b for a,b in data),
                saving_us=st.median(gains),wins=sum(g>0 for g in gains),pairs=rounds))
        summary.extend(rows)
        print('static15',stage,rank+3,label,
            [(r['variant'],r['bitdiff'],round(r['saving_us'],2),r['wins']) for r in
             sorted(rows,key=lambda a:-a['saving_us'])[:4]],flush=True)
        bench.csvsave(D/'summary.csv',summary);bench.csvsave(D/'timings.csv',timing)
        return rows
    def select(label,stage):
        entries=[r for r in summary if r['label']==label and r['stage']==stage]
        scores={}
        for j in range(16):
            rows=[r for r in entries if r['variant']==j]
            if len(rows)!=2 or any(r['bitdiff'] or r['saved']<=0 for r in rows):continue
            worst=min(r['saving_us'] for r in rows)
            if stage=='paired' and (worst<.45 or any(r['wins']<.8*r['pairs'] for r in rows)):continue
            if worst>0:scores[j]=worst
        return sorted(scores,key=lambda v:-scores[v])
    for stage in ['screen','paired']:
        for rank in [0,1]:
            torch.cuda.set_device(rank)
            assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
            stream=torch.cuda.Stream(device=rank)
            with torch.inference_mode(),torch.cuda.stream(stream):
                torch.cuda.manual_seed(9862+rank+(stage=='paired')*15)
                for i,label in enumerate(selected):
                    ids=list(range(16)) if stage=='screen' else select(label,'screen')[:3]
                    rows=measure(rank,stream,label,1838+i*12+rank,stage,ids,5 if stage=='screen' else 17)
    chosen={label:select(label,'paired')[0] for label in selected if select(label,'paired')}
    (D/'choice.json').write_text(json.dumps(chosen,indent=2))
    files=[D/n for n in ('static15.py','static15.cu','benchstatic.py','build.sh','libstatic15.so','proof.py',
                         'proof.csv','summary.csv','timings.csv','control.json','choice.json')]
    files.extend([P/n for n in ('p13.py','libp13.so','bench13.py')])
    files.extend([L/n for n in ('lane14.py','liblane14.so')])
    files.extend([D.parent/'head14/head14.cu',D.parent/'bench.py',D.parent/'distribution.py'])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                     for f in files},indent=2))
    print('H12Static15 FINISHED',chosen,flush=True)

if __name__=='__main__':
    os.umask(0o077)
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    assert not (D/'verified.json').exists()
    run()
