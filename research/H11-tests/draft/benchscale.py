"""Standalone fixed-shape SM75 comparison of only the post-collective operations."""
import os,sys,statistics,csv,math
from pathlib import Path
def run():
    visible=os.getenv('CUDA_VISIBLE_DEVICES','')
    if visible!='3,4':
        sys.path.insert(0,str(Path('../..').resolve()))
        from run_local_probe import GPUS
        assert visible==','.join(GPUS)
    import torch
    assert torch.cuda.device_count()==2
    import torch,scale11
    rows=[]
    for rank in [0,1]:
        torch.cuda.set_device(rank)
        assert torch.cuda.get_device_capability()==(7,5) and '2080 Ti' in torch.cuda.get_device_name()
        with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream(device=rank)):
            torch.manual_seed(4611+rank)
            def original():
                shared=g.view(2,8).amax(dim=0)
                return p*(s/shared).to(p.dtype).unsqueeze(-1), shared
            def check():
                v,m=original()
                for j,t in enumerate((64,128,256)):
                    z,b=scale11.fused(p,s,g,t)
                    mismatch[j,0]+=(z.view(torch.int16)!=v.view(torch.int16)).sum()
                    mismatch[j,1]+=(b.view(torch.int32)!=m.view(torch.int32)).sum()
            mismatch=torch.zeros((3,2),dtype=torch.int64,device='cuda')
            # Exhaust all finite FP16 payload bits, then stress row maxima and division.
            raw=torch.arange(65536,dtype=torch.int32,device='cuda').short().view(torch.float16)
            raw=torch.where(torch.isfinite(raw),raw,0.).repeat(2)
            for i in range(128):
                p=raw[i*512:i*512+24576].view(8,3072).contiguous()
                if i%2==0:
                    g=torch.pow(2.,torch.randint(0,30,(16,),device='cuda').float())
                else:
                    g=1.+torch.rand(16,device='cuda')*1024
                s=g[rank*8:rank*8+8].clone()
                check()
            assert mismatch.sum().item()==0,mismatch.tolist()
            g=torch.pow(2.,torch.randint(0,4,(16,),device='cuda').float())
            s=g[rank*8:rank*8+8].clone()
            p=(torch.randn((8,3072),device='cuda')*43).half()
            graphs={}
            for t in (0,64,128,256):
                fn=original if not t else lambda:scale11.fused(p,s,g,t)
                for _ in range(5):fn()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                    for j in range(5):out=fn()
                graphs[t]=graph
            timing={t:[] for t in graphs}
            for step in range(24):
                for t in list(graphs)[::1 if step%2==0 else -1]:
                    graph=graphs[t]
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(48):graph.replay()
                    end.record();end.synchronize()
                    if step>=3:timing[t].append(start.elapsed_time(end)*1000/48)
            ref=statistics.median(timing[0])
            for t,ms in timing.items():
                med=statistics.median(ms)
                row=dict(rank=rank,threads=t,five_layers_us=round(med,3),p90_us=round(sorted(ms)[18],3),
                         saved_us=round(ref-med,3),checked_payload=128*24576,checked_max=128*8,bitdiff=0)
                rows.append(row);print(row,flush=True)
    with Path(__file__).with_name('scale-timing.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
if __name__=='__main__':run()

