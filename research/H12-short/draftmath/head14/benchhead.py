"""C12 versus P13 on both real D7 vocabs, dynamic replacement and all LM head rows."""
from pathlib import Path
from types import SimpleNamespace
import os,subprocess,csv,json,random,statistics as S,hashlib,time,sys
D=Path(__file__).resolve().parent
sys.path.extend((str(D.parent),str(D.parent/'p13')))
import bench
def run():
    ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(ids)==2 and os.environ.get('CUDA_VISIBLE_DEVICES') in (','.join(ids),'3,4')
    os.environ['CUDA_VISIBLE_DEVICES']='3,4'
    import torch,stage13,p13,head14,distribution as dist,numpy as np
    import torch.nn.functional as F
    assert torch.cuda.device_count()==2
    torch.set_num_threads(1)
    timings=[];results=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        stream=torch.cuda.Stream(device=rank)
        with torch.inference_mode(),torch.cuda.stream(stream):
            torch.cuda.manual_seed(13141+rank)
            def vals(*sz):return torch.randn(sz,dtype=torch.float16,device='cuda')
            def diff(a,b):
                return (a.view(torch.int16)!=b.view(torch.int16)).sum()
            head=np.asarray(dist.tensor(dist.target,'lm_head.weight')[rank*124160:(rank+1)*124160])
            full=torch.empty((124160,2048),dtype=torch.float16,device='cuda')
            for j in range(0,len(head),2048):
                sub=dist.fp16(head[j:j+2048])
                full[j:j+len(sub)].copy_(torch.from_numpy(sub).view(torch.float16))
            encoded=full.new_empty((len(full),1536))
            flags=torch.empty((len(full),),dtype=torch.int16,device='cuda')
            head14.encode(full,encoded,flags)
            restored=head14.decompress(encoded,flags)
            assert torch.equal(restored.view(torch.int16),full.view(torch.int16))
            marked=flags.nonzero().flatten().to(torch.int32)
            print('C12 full head',rank+3,'exact',full.numel(),'marked rows',len(marked),flush=True)
            del restored,encoded,flags
            chosen=np.sort(np.fromfile(bench.LAB/f'map{rank}.bin','<i4')[:24576])
            d=SimpleNamespace(N=24576,method=-1,head_weight=None,mode='P',updating=True,
                              slots=torch.randperm(24576,dtype=torch.int32,device='cuda')[:512].contiguous())
            def init0(w,r):
                if d.head_weight is None:
                    d.head_weight=w
                    d.chosen=torch.from_numpy(chosen).cuda()
                    d.slim=w.index_select(0,d.chosen)
            def bind0(x,w,r):return F.linear(x,d.slim)
            d.init=init0;d.prepare=lambda req:None;d.learn=lambda toks,count:None;d.bind=bind0
            obj=head14.install(d,0)
            d.init(full,rank);d.prepare(None)
            old=p13.pack(d.slim)
            previous=obj.previous.clone()
            hx=vals(7,2048)
            def swap(num,high):
                if not num:return
                idx=d.slots[torch.randperm(512,device='cuda')[:num]].long()
                ids=torch.randint(0,len(full),size=(num,),dtype=torch.int32,device='cuda')
                z=min(num,len(marked))
                if high and z:ids[:z].copy_(marked[:z])
                d.chosen.index_copy_(0,idx,ids)
                d.slim.index_copy_(0,idx,full.index_select(0,ids))
            def execute(j):
                # Include one update op per graph for both baselines.
                if j==-1:
                    stage13.update(d.slim,old,d.slots,d.chosen,previous)
                    return p13.launch(4,hx,old)
                obj.variant=j
                d.learn(None,None)
                return d.bind(hx,full,rank)
            graph={};outputs={}
            for j in range(-1,12):
                execute(j)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):outputs[j]=execute(j)
                graph[j]=g
            stream.synchronize()
            err=torch.zeros(13,device='cuda',dtype=torch.int64)
            count=0;slot_count=0
            for it in range(80):
                if it%19==0:
                    d.slots.copy_(torch.randperm(24576,dtype=torch.int32,device='cuda')[:512])
                    d.prepare(None)
                    previous.copy_(obj.previous)
                    stage13.encode_into(d.slim,old)
                swap((0,1,7,2,64,512,3,7,4,0,1)[it%11],it%2==1)
                hx.normal_().mul_(2**((it%26)-17))
                if it%19==3:hx.zero_();hx[:,::32]=1.
                if it%19==7:hx.fill_(0.25)
                if it%19==9:hx.clamp_(-1.,1.).mul_(2**14)
                y=F.linear(hx,d.slim)
                for j in range(-1,12):
                    graph[j].replay()
                    err[j].add_(diff(y,outputs[j]))
                count+=y.numel()
                if it%5==0 or it%11==5:
                    assert torch.equal(head14.decompress(obj.packed,obj.flags).view(torch.int16),d.slim.view(torch.int16))
                    slot_count+=d.slim.numel()
            bad=err.cpu().tolist()
            print('C12 bitdiff',rank+3,bad,'counts',count,'slot_count',slot_count,flush=True)
            assert bad[-1]==0
            hx.normal_()
            for _ in range(6):
                for g in graph.values():g.replay()
            events=[];rounds=15;iters=12;rng=random.Random(677+rank)
            for pair in range(rounds):
                order=list(range(12));rng.shuffle(order)
                for j in order:
                    for current in ([-1,j] if rng.choice([False,True]) else [j,-1]):
                        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        g=graph[current];g.replay()
                        trg=previous if current<0 else obj.previous
                        a.record()
                        for _ in range(iters):
                            # Recode seven changing positions on every pass.
                            trg[:7].fill_(-1);g.replay()
                        b.record();events.append((pair,j,current,a,b))
            stream.synchronize()
            data={}
            for pair,j,current,a,b in events:
                us=1000*a.elapsed_time(b)/iters
                timings.append(dict(gpu=3+rank,variant=j,pair=pair,arm=current,us=us))
                data[pair,j,current]=us
            for j in range(12):
                before=[data[it,j,-1] for it in range(rounds)]
                after=[data[it,j,j] for it in range(rounds)]
                delta=[a-b for a,b in zip(before,after)]
                results.append(dict(gpu=3+rank,variant=j,compared=count,bitdiff=bad[j],
                              full_table=full.numel(),dynamic=slot_count,shifted_rows=len(marked),
                              baseline_us=S.median(before),new_us=S.median(after),saving_us=S.median(delta),
                              wins=sum(x>0 for x in delta),pairs=rounds))
            print('C12 timing',rank+3,[(r['variant'],round(r['saving_us'],2),r['wins']) for r in results if r['gpu']==3+rank],flush=True)
            bench.csvsave(D/'summary.csv',results);bench.csvsave(D/'timings.csv',timings)
            del graph,outputs,obj,d,full
    files=[D/n for n in ('head14.py','head14.cu','build.sh','libhead14.so','benchhead.py','summary.csv','timings.csv')]
    files.extend([D.parent/'distribution.py',D.parent/'bench.py',*[D.parent/'p13'/n for n in
                  ('p13.py','stage13.py','libp13.so','librefresh13.so')]])
    (D/'verified.json').write_text(json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2)+'\n')
if __name__=='__main__':run()
