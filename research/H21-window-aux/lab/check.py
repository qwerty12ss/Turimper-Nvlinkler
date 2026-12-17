from pathlib import Path
import os,sys,ctypes as ct,inspect,random,time,statistics as st,csv
F,K,N=[Path(os.environ[t]) for t in ('F','K','N')]
sys.path.insert(0,str(K))
import importlib.util
spec=importlib.util.spec_from_file_location("keep8",K/"keep8.py"); b=importlib.util.module_from_spec(spec);sys.modules["keep8"]=b;spec.loader.exec_module(b)
from keep8 import X,Rank,Mode,check,torch,np,C,B,Keep
assert __debug__
dest=F/'data'
for file in ['mix.json','profiles/512.json']:
 assert (N/file).read_bytes()==(b.REF/file).read_bytes()
lib=N/'.build/site/vllm/h12_keep.so'
assert B.sha(lib)==B.sha(K/'keep8.so')=='89462b8518c02101b5dc318941c25af6b2ac700402c33390f15654468eac7290'
runtime=ct.CDLL(str(Path((N/'runtime').read_text().strip())/'libstage.so'))
base=Keep(lib,runtime)
trial=Keep(F/'src/route.so',runtime)
class Both:
 def bind(self,*a):
    base.bind(*a)
    trial.bind(*a)
def run(x,y,stream,v):
 y.t.meta.copy_(x.start)
 launch=trial.call if v.mode else base.call
 for args,t,_,mapped in y.calls:
    check(launch(*args,t,mapped,v.mode or 4,stream))
b.run=run
b.api=Both()
exec(inspect.getsource(b.stress).replace('rank.r+3','rank.r+1').replace('x8 modes','all compared modes'),vars(b))
tag=sys.argv[1]
variants=[0]+[int(x) for x in sys.argv[2:]]
b.MODES=[Mode(i) for i in variants]
modes={0:'H18',1:'M',2:'S',3:'MS',4:'T',5:'MT',6:'ST',7:'MST'}
checks=[];rows=[]
rng=random.Random(2431 if tag=='screen' else 2417)
scenarios={k:C.scenarios(k) for k in (128,256,512)}
if tag=='cpu':
 for k,(seq,states,miss,mp,ids) in scenarios.items():print(k,seq.shape,miss.sum(),ids)
 sys.exit(0)
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['AUX_DEVICES'] and torch.cuda.device_count()==2
ranks=[]
def timed(rank,x,k,label,rounds,first):
 s=rank.s
 y=x.output(1);y.reset()
 graphs={};ev={}
 for v in b.MODES:
    run(x,y,s.cuda_stream,v)
    s.synchronize()
    g=graphs[v.mode]=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=s):run(x,y,s.cuda_stream,v)
    a,z=ev[v.mode]=[torch.cuda.Event(enable_timing=True) for i in range(2)]
    a.record(s);g.replay();z.record(s);s.synchronize()
 for i in range(3):
    for g in graphs.values():g.replay()
 s.synchronize()
 for it in range(rounds):
    order=variants.copy();rng.shuffle(order)
    for position,j in enumerate(order+order[::-1]):
        a,z=ev[j]
        a.record(s);graphs[j].replay();z.record(s);z.synchronize()
        rows.append(dict(k=k,gpu=rank.r+1,case=label,start=first,length=x.n,block=it,order=position,arm=modes[j],us=a.elapsed_time(z)*1000/x.n))
 B.csvfile(dest/(tag+'.csv'),rows)
for r in (0,1):
 with torch.cuda.device(r):
    assert torch.cuda.get_device_capability(r)==(7,5) and '2080 Ti' in torch.cuda.get_device_name(r)
    s=torch.cuda.Stream(device=r)
    with torch.cuda.stream(s):
        rank=Rank(r,s,b.api);ranks.append(rank)
        n=b.stress(rank)
        # Compare FP32 routing probabilities exactly even for near-equal logits.
        a=np.random.default_rng(1321+r).normal(size=(6,40,8,256)).astype('f2')
        a[1]*=np.float16(0.00001);a[2]=np.round(a[2]);a[3]*=128;a[4]=np.nextafter(a[4]*0+1,a[4])
        b.compare_all(X(rank,a,C.seed(),layers=[1]),'near')
        print('random logits and ties verified',r+1,flush=True)
for k,(seq,states,miss,mapped,cho) in scenarios.items():
 for r,rank in enumerate(ranks):
    with torch.cuda.device(r),torch.cuda.stream(rank.s):
        x=X(rank,b.logits(seq),states[0])
        ref=b.compare_all(x,k,states[-1],seq,mapped)
        assert int(ref.t.meta[C.IDX,C.STAT+2].sum())==int(miss.sum())
        checks.append(dict(k=k,gpu=r+1,edge_cases=n,windows=len(seq),layers=38*len(seq),misses=int(miss.sum()),variants='/'.join(modes[i] for i in variants),prob_diff=0,id_diff=0,metadata_diff=0,weight_diff=0))
        B.csvfile(dest/(tag+'-checks.csv'),checks)
        del x,ref
        print('verified',checks[-1],flush=True)
for k,(seq,states,miss,mapped,cho) in scenarios.items():
 for r,rank in enumerate(ranks):
    with torch.cuda.device(r),torch.cuda.stream(rank.s):
        if tag=='screen':cases=[('hit',cho[1],1,21),('one',cho[2],1,13),('series',40,8,9)]
        else: cases=[('early',3,16,15),('late',167,16,15)]
        for label,i,n,rounds in cases:
            x=X(rank,b.logits(seq[i:i+n]),states[i],trace=False)
            timed(rank,x,k,label,rounds,i)
            print('timed',k,r+1,label,int(miss[i:i+n].sum()),flush=True)
print('COMPLETE',tag,len(rows))
