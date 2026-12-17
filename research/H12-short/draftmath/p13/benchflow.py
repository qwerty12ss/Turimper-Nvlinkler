"""Local exact H12 P13 projection suite with mutable D7 slots and graph replay.
The linear module stub calls the same bias-free F.linear as cuda_unquantized_gemm.
Selection policy and TP collectives are outside this isolated benchmark."""
import os,subprocess,csv,json,random,statistics as S,hashlib,time,sys
from pathlib import Path
from types import SimpleNamespace
import bench13
import bench
D=Path(__file__).resolve().parent
LAB=bench.LAB
V=bench13.V
def run():
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,stage13,p13,distribution as dist,numpy as np
    import torch.nn.functional as F
    assert torch.cuda.device_count()==2
    torch.set_num_threads(1)
    def cuda_unquantized_gemm(layer,x,w,bias):return F.linear(x,w,bias)
    class UnquantizedLinearMethod:
        def __init__(self):self._gemm_impl=cuda_unquantized_gemm
    timings=[];results=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(82561+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            def diff(a,b):
                return (a.view(torch.int16)!=b.view(torch.int16)).sum()
            tests=[]
            variants=stage13.DEFAULT.copy()
            for i in range(5):
                for label in ('o','gate_up','down') if i else ('fc','o','gate_up','down'):
                    w=bench13.weight(label,i,rank)
                    layer=SimpleNamespace(weight=torch.nn.Parameter(w,requires_grad=False),
                                          bias=None,quant_method=UnquantizedLinearMethod())
                    tests.append((label,layer,w,vals(8,w.size(1))))
            saved=stage13.activate([(name,m) for name,m,_,_ in tests],variants)
            assert saved==45*1024*1024,saved
            fallback_count=0
            for name,m,w,x in tests:
                for rows in (1,9,64):
                    y=vals(rows,w.size(1))
                    expected=F.linear(y,w)
                    actual=m.quant_method._gemm_impl(m,y,m.weight,None)
                    assert int(diff(expected,actual))==0
                    fallback_count+=expected.numel()
            print('dense fallback',3+rank,'compared',fallback_count,'net saved',saved,flush=True)
            head=np.asarray(dist.tensor(dist.target,'lm_head.weight')[rank*124160:(rank+1)*124160])
            full=torch.empty((124160,2048),dtype=torch.float16,device='cuda')
            for j in range(0,len(head),2048):
                sub=dist.fp16(head[j:j+2048])
                full[j:j+len(sub)].copy_(torch.from_numpy(sub).view(torch.float16))
            chosen=np.sort(np.fromfile(LAB/f'map{rank}.bin','<i4')[:24576])
            d=SimpleNamespace(N=24576,method=-1,head_weight=None,mode='P',updating=True,
                              slots=torch.randperm(24576,dtype=torch.int32,device='cuda')[:512].contiguous())
            def init0(w,r):
                if d.head_weight is None:
                    d.head_weight=w
                    d.chosen=torch.from_numpy(chosen).cuda()
                    d.slim=w.index_select(0,d.chosen)
            def prepare0(req):pass
            def learn0(toks,count):pass
            def bind0(x,w,r):return F.linear(x,d.slim)
            d.init=init0;d.prepare=prepare0;d.learn=learn0;d.bind=bind0
            dynamic=stage13.DynamicHead(d,variants['head']);dynamic.enable()
            d.init(full,rank);d.prepare(None)
            hx=vals(7,2048)
            def execute(new,label):
                out=[]
                if label in ('head','all') and new:d.learn(None,None)
                if label!='head':
                    for name,m,w,x in tests:
                        if label not in ('all','static',name):continue
                        if new:y=m.quant_method._gemm_impl(m,x,m.weight,None)
                        else:y=F.linear(x,w)
                        out.append(y)
                if label in ('head','all'):
                    out.append(d.bind(hx,full,rank) if new else F.linear(hx,d.slim))
                return out
            graph={};outputs={}
            for label in ('o','gate_up','down','fc','head','static','all'):
                for new in (False,True):
                    execute(new,label)
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream):outputs[new,label]=execute(new,label)
                    graph[new,label]=g
            stream.synchronize()
            names=[a[0] for a in tests]+['head']
            err=torch.zeros(len(names)+1,device='cuda',dtype=torch.int64)
            count={k:0 for k in set(names)}
            slot_count=0
            def swap(num):
                if not num:return
                idx=d.slots[torch.randperm(512,device='cuda')[:num]].long()
                ids=torch.randint(0,len(full),size=(num,),dtype=torch.int32,device='cuda')
                d.chosen.index_copy_(0,idx,ids)
                d.slim.index_copy_(0,idx,full.index_select(0,ids))
            for it in range(52):
                if it%17==0:
                    d.slots.copy_(torch.randperm(24576,dtype=torch.int32,device='cuda')[:512])
                    d.prepare(None)
                swap((0,1,7,2,64,512,3,7,4,0,1)[it%11])
                for x in [a[-1] for a in tests]+[hx]:
                    x.normal_().mul_(2**((it%26)-17))
                    if it%19==3:x.zero_();x[:,::32]=1.
                    if it%19==7:x.fill_(0.25)
                    if it%19==9:x.clamp_(-1.,1.).mul_(2**14)
                for new in (False,True):graph[new,'all'].replay()
                for j,(a,b) in enumerate(zip(outputs[False,'all'],outputs[True,'all'])):
                    err[j].add_(diff(a,b));count[names[j]]+=a.numel()
                if it%5==0 or it%11==5:
                    err[-1].add_(diff(stage13.decompress(dynamic.packed),d.slim))
                    slot_count+=d.slim.numel()
            bad=err.cpu().tolist()
            print('pipeline bitdiff',rank+3,bad,'counts',count,'slot_count',slot_count,flush=True)
            if any(bad):raise RuntimeError('P13 integrated output mismatch')
            for a in tests:a[-1].normal_()
            hx.normal_()
            for _ in range(6):
                for g in graph.values():g.replay()
            events=[];rounds=15;iters=10;rng=random.Random(677+rank)
            for pair in range(rounds):
                order=['o','gate_up','down','fc','head','static','all']
                rng.shuffle(order)
                for label in order:
                    for current in ([False,True] if rng.choice([False,True]) else [True,False]):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graph[current,label]
                        g.replay()
                        if current and label in ('head','all'):swap(7)
                        a.record()
                        for _ in range(iters):g.replay()
                        b.record();events.append((pair,label,current,a,b))
            stream.synchronize()
            data={}
            for pair,label,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters
                timings.append(dict(gpu=3+rank,label=label,pair=pair,arm=int(current),us=us))
                data[pair,label,current]=us
            for label in order:
                old=[data[it,label,False] for it in range(rounds)]
                new=[data[it,label,True] for it in range(rounds)]
                delta=[a-b for a,b in zip(old,new)]
                nelem=count[label] if label in count else sum(count.values())-(count['head'] if label=='static' else 0)
                results.append(dict(gpu=3+rank,label=label,variant=variants.get(label,-1),compared=nelem,
                              bitdiff=sum(bad),fallback_compared=fallback_count,head_recode_compared=slot_count,
                              baseline_us=S.median(old),new_us=S.median(new),saving_us=S.median(delta),
                              wins=sum(x>0 for x in delta),pairs=rounds))
            print('P13 pipeline',rank+3,[(r['label'],round(r['saving_us'],2),r['wins']) for r in results if r['gpu']==3+rank],flush=True)
            bench.csvsave(D/'flow.csv',results)
            bench.csvsave(D/'flow-timings.csv',timings)
            del graph,outputs,tests,dynamic,d,full
    files=[D/n for n in ('p13.py','p13.cu','build.sh','libp13.so','stage13.py','refresh13.cu','librefresh13.so',
                          'buildrefresh.sh','bench13.py','benchflow.py','flow.csv','flow-timings.csv')]
    files.extend([D.parent/'distribution.py',D.parent/'bench.py',V/'layers/linear.py',V/'layers/utils.py'])
    (D/'flow-verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':run()
