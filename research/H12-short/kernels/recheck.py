"""MoE control factorial plus direct whole-path narrow screening, then independent timing."""
from campaign import *
import campaign as C
from gen_narrow import variants

def audit(vs,out):
    tests=[(k,rt,meta) for k,rt,meta in cross.cases() if k==51250]
    k,route,meta=tests[0]
    rows=[];graphs={};labels={};scratch=[]
    for r,s in enumerate(C.streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            data=cross.bundle(route,C.banks[r])
            y=alloc();scratch.extend((data,y))
            for v in vs:
                marks=[]
                for i in range(len(data)):
                    names=['start','join']+(['merged13'] if v.merged else ['w13','silu'])+['w2','sum']
                    marks.append([(n,torch.cuda.Event(enable_timing=True,external=True)) for n in names])
                def issue():
                    for i,d in enumerate(data):
                        seq=iter(marks[i])
                        def event(name):
                            tag,e=next(seq);assert tag==name
                            e.record(s)
                        launch(d,y,s.cuda_stream,v,'full',False,event)
                labels[r,v.name]=marks
                graphs[r,v.name]=capture(s,issue,1)
    rng=random.Random(4373)
    for it in range(9):
        order=list(vs);rng.shuffle(order)
        for v in order:
            for r,s in enumerate(C.streams):
                with torch.cuda.device(r),torch.cuda.stream(s):
                    graphs[r,v.name].replay()
            for r,s in enumerate(C.streams):
                with torch.cuda.device(r),torch.cuda.stream(s):
                    s.synchronize()
                    marks=labels[r,v.name]
                    spans={}
                    for block in marks:
                        for (prev,a),(key,b) in zip(block,block[1:]):
                            spans[key]=spans.get(key,0.)+1000*a.elapsed_time(b)
                    spans['wall']=1000*marks[0][0][1].elapsed_time(marks[-1][-1][1])
                    for stage,t in spans.items():
                        rows.append(dict(k=k,gpu=r+3,variant=v.name,rep=it,step=stage,us=t))
    csvfile(out/'events.csv',rows)
    agg=[]
    for gpu,name,step in sorted(set((z['gpu'],z['variant'],z['step']) for z in rows)):
        us=st.median(z['us'] for z in rows if (z['gpu'],z['variant'],z['step'])==(gpu,name,step))
        agg.append(dict(k=k,gpu=gpu,variant=name,step=step,median_us=us))
    csvfile(out/'events-summary.csv',agg)
    print('Timing markers',len(agg),'sensor rows, diagnostic only',flush=True)

def main(out):
    init_campaign(out)
    ref=Step()
    control=[ref,
      Step('mask_old',0,0,22128,0),Step('mask_rebuild',1,1,22128,0),
      Step('mask_hints',3,6,22128,0),Step('mask_rate',111,6,22128,0),
      Step('mask_13hint',3,1,22128,0),Step('mask_2hint',1,6,22128,0),
      Step('rate_n32',111,20240,22128,0),Step('rate_n32_hints',111,20245,22128,0),
      Step('rate_n32_nol1',111,20248,22128,0),Step('n32_13',20142,6,22128,0)]
    vs=list(control)
    for code in (1,2,3,4,5,9):
        vs.append(Step(f'merged_cache{code}',mix2=code))
    for k,f,kind,warp,u,mode in variants(False):
        if (u==4 and not kind) or (kind==1 and u==4 and warp in (2,4)):
            vs.append(Step(f'merged_{k}',mix2=k))
    print('Control factorial and merged variants',len(vs)-1,flush=True)
    order,d=screen(vs,out,rounds=9)
    short=[ref]
    for v in order:
        if v.merged:
            short.append(v)
            if len(short)==4:break
    for v in control:
        if v.name=='rate_n32_hints':short.append(v)
    # The causal readout is the full-span graph above. Per-kernel markers have their own observer overhead.
    audit(control+[v for v in short[1:] if v.merged],out)
    edges(short,out)
    final(short,out)
if __name__=='__main__':main(Path(sys.argv[1]))
