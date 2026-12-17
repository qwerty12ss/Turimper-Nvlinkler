"""Exact in-place D7 packing with the actual R4 refresh and online update kernels.
Only legal local synthetic candidate IDs are generated. No request data enters the test."""
from pathlib import Path
from types import SimpleNamespace
import os,subprocess,csv,json,random,statistics as S,hashlib,time,sys,ctypes as C
D=Path(__file__).resolve().parent
sys.path.extend((str(D.parent),str(D.parent/'p13'),str(D.parent/'head14')))
import bench
E=bench.LAB.parent/'tp2-H12-round4-engine-1216'
NEXT=D.parents[1]/'policy/witness/next/tree19.so'
SPAN=D.parents[1]/'policy/witness/span/tree20.so'
def run():
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,stage13,p13,head14,alias14,distribution as dist,numpy as np
    import torch.nn.functional as F
    assert torch.cuda.device_count()==2
    P=C.c_void_p
    trees=[C.CDLL(str(E/'tree7.so')),C.CDLL(str(NEXT)),C.CDLL(str(SPAN))]
    for tree in trees:
        tree.reset_policy.argtypes=[P]
        tree.fetch10.argtypes=[P,P]
        tree.config10.argtypes=[C.c_int,C.c_int,P]
        tree.online10.argtypes=[P,P,C.c_int]+[P]*9
    online=C.CDLL(str(E/'online.so')).online7
    online.argtypes=[P,P,C.c_int]+[P]*7
    refresh=C.CDLL(str(E/'refresh9.so')).refresh9
    refresh.argtypes=[P]*5
    torch.set_num_threads(1)
    timings=[];results=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(9098+rank)
            rng=np.random.default_rng(3751+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            def diff(a,b):return (a.view(torch.int16)!=b.view(torch.int16)).sum()
            head=np.asarray(dist.tensor(dist.target,'lm_head.weight')[rank*124160:(rank+1)*124160])
            full=torch.empty((124160,2048),dtype=torch.float16,device='cuda')
            for j in range(0,len(head),2048):
                sub=dist.fp16(head[j:j+2048])
                full[j:j+len(sub)].copy_(torch.from_numpy(sub).view(torch.float16))
            order=np.fromfile(bench.LAB/f'map{rank}.bin','<i4')
            chosen=np.sort(order[:24576])
            d=SimpleNamespace(N=24576,method=-1,head_weight=None,mode='P',updating=False)
            cfg=np.zeros(60,dtype=np.float32)
            def init0(w,r):
                if d.head_weight is None:
                    d.head_weight=w
                    d.chosen=torch.from_numpy(chosen).cuda()
                    d.slim=w.index_select(0,d.chosen)
            def bind0(x,w,r):return F.linear(x,d.slim)
            def prepare0(req):
                assert torch.equal(d.slim.view(torch.int16),full.index_select(0,d.chosen).view(torch.int16))
                d.tree=trees[min(req//6,len(trees)-1)]
                d.use7=req%6==2
                assert d.tree.reset_policy(stream.cuda_stream)==0
                assert d.tree.config10(3,0,cfg.ctypes.data)==0
                d.mode='R' if req%6==5 else 'P'
                d.updating=d.mode=='P' and req%6!=4
                if d.mode=='R':return
                nxt=torch.from_numpy(np.sort(rng.choice(order,size=24576,replace=False))).cuda()
                assert nxt.dtype==torch.int32
                assert refresh(full.data_ptr(),nxt.data_ptr(),d.chosen.data_ptr(),
                               d.slim.data_ptr(),stream.cuda_stream)==0
                assert torch.equal(nxt,d.chosen) and torch.equal(d.slim.view(torch.int16),full.index_select(0,nxt).view(torch.int16))
                if d.updating:
                    if req%6==0:slots=np.arange(0,512*3,3,dtype=np.int32)
                    elif req%6==1:slots=np.arange(24576-512,24576,dtype=np.int32)
                    elif req%6==2:slots=np.arange(512,dtype=np.int32)
                    else:slots=rng.choice(24576,size=512,replace=False).astype(np.int32)
                    d.slots=torch.from_numpy(slots).cuda()
                    d.active=torch.zeros(124160,dtype=torch.uint8,device='cuda')
                    d.active[d.chosen.long()]=1
                    d.cursor=d.chosen.new_zeros(1)
            def learn0(toks,count):
                if not d.updating:return
                if d.use7:
                    assert online(toks.data_ptr(),count.data_ptr(),124160*rank,full.data_ptr(),
                           d.slim.data_ptr(),d.chosen.data_ptr(),d.slots.data_ptr(),d.active.data_ptr(),
                           d.cursor.data_ptr(),stream.cuda_stream)==0
                    return
                assert d.tree.online10(toks.data_ptr(),count.data_ptr(),124160*rank,full.data_ptr(),
                      d.slim.data_ptr(),d.chosen.data_ptr(),d.slots.data_ptr(),d.active.data_ptr(),
                      d.cursor.data_ptr(),tiles.data_ptr(),path.data_ptr(),stream.cuda_stream)==0
            d.init=init0;d.prepare=prepare0;d.learn=learn0;d.bind=bind0;d.finish=lambda:None
            obj=alias14.install(d,0)
            d.init(full,rank)
            hx=vals(7,2048)
            path=torch.arange(8,dtype=torch.int32,device='cuda')
            graphs={};outs={}
            for j in range(16):
                obj.variant=j
                d.bind(hx,full,rank)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):outs[j]=d.bind(hx,full,rank)
                graphs[j]=g
            err=torch.zeros(16,device='cuda',dtype=torch.int64)
            count=0;slot_count=0;promoted=0
            last=6*len(trees)
            confirmed=[0 for _ in trees]
            for req in range(last+1):
                d.prepare(req)
                if d.mode=='R':
                    assert torch.equal(d.slim,full.index_select(0,d.chosen))
                    d.finish();continue
                mapped=obj.offsets.cpu().numpy()
                assert mapped.min()>=0 and mapped.max()<24576*1024 and (mapped%3072==0).all()
                assert len(np.unique(mapped))==6144
                if d.updating:assert not np.intersect1d(mapped//3072,d.slots.cpu().numpy()//3).size
                for it in range(11):
                    hx.normal_().mul_(2**((req*7+it)%22-13))
                    if it==4:hx.fill_(.25)
                    if d.updating:
                        local=rng.choice(order,size=8,replace=False).astype(np.int32)
                        if it and not d.use7:
                            # Confirm the previous online10 auxiliary suggestion. This
                            # exercises both destinations of the protected-slot swap.
                            prior=int(d.chosen[d.slots[480+it-1].long()].item())
                            if prior not in local[1:]:local[0]=prior
                        total=it%8+1
                        toks=torch.from_numpy(local+np.int32(rank*124160)).cuda()
                        num=torch.tensor([total],dtype=torch.int32,device='cuda')
                        scores=np.zeros((8,61,2),dtype='float32')
                        scores[:,:,1]=(np.arange(61)*2048)[None,:]
                        for step,v in enumerate(local):scores[step,v//2048]=[2.,float(v)]
                        tiles=torch.from_numpy(scores).cuda()
                        d.learn(toks,num)
                        assert torch.equal(d.slim.index_select(0,d.slots),full.index_select(0,d.chosen.index_select(0,d.slots)))
                    expected=full.index_select(0,d.chosen)
                    y=F.linear(hx,expected)
                    for j in range(16):
                        graphs[j].replay();err[j].add_(diff(y,outs[j]))
                    count+=y.numel()
                    if it in (0,5,10):
                        assert torch.equal(alias14.decompress(obj.packed,obj.flags,obj.offsets).view(torch.int16),
                                           expected.view(torch.int16))
                        slot_count+=expected.numel()
                if d.updating:promoted+=int(d.cursor.item())
                if d.updating and not d.use7:
                    stream.synchronize()
                    counters=np.zeros(64,dtype=np.int32)
                    assert d.tree.fetch10(counters.ctypes.data,None)==0
                    confirmed[min(req//6,len(trees)-1)]+=int(counters[45])
                if req!=last:
                    d.finish()
                    assert torch.equal(d.slim.view(torch.int16),full.index_select(0,d.chosen).view(torch.int16))
            bad=err.cpu().tolist()
            print('alias14 bitdiff',rank+3,bad,'compared',count,'state',slot_count,'promotions',promoted,flush=True)
            print('alias14 confirmed swaps per tree',rank+3,confirmed,flush=True)
            assert promoted>0 and d.updating and min(confirmed)>0
            old=p13.pack(expected)
            new=expected.new_empty((24576,1536))
            flags=obj.flags.clone()
            head14.encode(expected,new,flags)
            prev0=obj.previous.clone()
            prev1=prev0.clone()
            # Run just the format-specific recode and GEMM in all timed arms.
            # The common online10 kernel was tested above with the physical slot mapping.
            obj.learn0=lambda a,b:None
            def execute(j):
                if j==-1:
                    prev0[:7].fill_(-1)
                    stage13.update(expected,old,d.slots,d.chosen,prev0)
                    return p13.launch(4,hx,old)
                if j==-2:
                    prev1[:7].fill_(-1)
                    head14.update(expected,new,flags,d.slots,d.chosen,prev1)
                    return head14.launch(4,hx,new,flags)
                obj.previous[:7].fill_(-1)
                obj.variant=j;d.learn(None,None)
                return d.bind(hx,full,rank)
            hx.normal_()
            graph={}
            for j in range(-2,16):
                execute(j)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):out=execute(j)
                g.replay()
                if j<0 or bad[j]==0:assert int(diff(out,F.linear(hx,expected)))==0
                graph[j]=g
            for _ in range(4):
                for g in graph.values():g.replay()
            events=[];rounds=13;iters=10;rng=random.Random(677+rank)
            for pair in range(rounds):
                order=list(range(16));rng.shuffle(order)
                for j in order:
                    arms=[-1,-2,j];rng.shuffle(arms)
                    for current in arms:
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graph[current];g.replay();a.record()
                        for _ in range(iters):g.replay()
                        b.record();events.append((pair,j,current,a,b))
            stream.synchronize()
            data={}
            for pair,j,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters
                timings.append(dict(gpu=3+rank,variant=j,pair=pair,arm=current,us=us))
                data[pair,j,current]=us
            for j in range(16):
                before=[data[it,j,-1] for it in range(rounds)]
                compact=[data[it,j,-2] for it in range(rounds)]
                after=[data[it,j,j] for it in range(rounds)]
                delta=[a-b for a,b in zip(before,after)]
                vs12=[a-b for a,b in zip(compact,after)]
                results.append(dict(gpu=3+rank,variant=j,compared=count,bitdiff=bad[j],
                              dynamic=slot_count,promotions=promoted,min_swaps=min(confirmed),c12_us=S.median(compact),vs12_us=S.median(vs12),
                              baseline_us=S.median(before),new_us=S.median(after),saving_us=S.median(delta),
                              wins=sum(x>0 for x in delta),pairs=rounds))
            print('alias14 timing',rank+3,[(r['variant'],round(r['saving_us'],2),round(r['vs12_us'],2)) for r in results if r['gpu']==3+rank],flush=True)
            d.finish()
            assert torch.equal(d.slim.view(torch.int16),expected.view(torch.int16))
            bench.csvsave(D/'summary.csv',results);bench.csvsave(D/'timings.csv',timings)
            del graph,graphs,outs,obj,d,full
    files=[D/n for n in ('alias14.py','alias14.cu','build.sh','libalias14.so','benchalias.py','summary.csv','timings.csv')]
    files.extend([D.parent/'distribution.py',D.parent/'bench.py',E/'tree7.so',E/'refresh9.so',E/'online.so',NEXT,SPAN,
                  *[D.parent/'p13'/n for n in ('p13.py','stage13.py','libp13.so','librefresh13.so')],
                  *[D.parent/'head14'/n for n in ('head14.py','libhead14.so')]])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':run()
