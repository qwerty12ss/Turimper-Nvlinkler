"""Layer 20, real resident FP8 + NVFP4 shards, K7. No cache changes."""
from micro import *
import numpy as np
import ctypes as c

P,I=c.c_void_p,c.c_int
OUT=here/'results4';SRC=here/'src4'
ORDERS=['H9','heavy','stripe']
KERNELS=['H9','single','bcast','ahead','ahead2']
def libs():
    route={};mix={}
    for name in ORDERS:
        l=c.CDLL(str(ref/'route75.so' if name=='H9' else SRC/(name+'.so')))
        l.prepare_joint.argtypes=[P]*7+[I,P]
        route[name]=l
    for name in KERNELS:
        l=c.CDLL(str(ref/'libmixed2.so' if name=='H9' else SRC/(name+'.so')))
        l.w13.argtypes=l.w2.argtypes=[P]*3+[I]+[P]*8+[I,P]
        l.combine.argtypes=[P]*6
        mix[name]=l
    return route,mix
def load(k,tag,r):
    src=perf/f'tp2-ncu-5-1214/control/sample-{tag}-{r}'
    d=[torch.from_numpy(np.fromfile(src/str(i),dtype='u1')).cuda() for i in range(16)]
    return d,int((src/'offset').read_text())
def alloc():
    def i(n):return torch.zeros(n,device='cuda',dtype=torch.int32)
    def x(shape):return torch.full(shape,float('nan'),device='cuda',dtype=torch.half)
    return dict(plan=i((64,4)),cnt=i(1),logical=i(64),stats=i(3),w13=x((64,512)),
                silu=x((64,256)),w2=x((64,2048)),sum=x((8,2048)))
def call(inputs,out,stream,order,engine,what):
    d,off=inputs
    u=[x.data_ptr() for x in d]
    v={k:x.data_ptr() for k,x in out.items()}
    st=stream.cuda_stream
    args=(v['plan'],v['cnt'],u[3],off)
    if what=='full':
        assert order.prepare_joint(u[0],u[2],v['logical'],0,v['plan'],v['cnt'],v['stats'],0,st)==0
    if what in ('full','w13'):
        assert engine.w13(*args,u[4],u[6],u[7],u[10],u[11],u[12],v['w13'],v['w13'],4,st)==0
    if what=='full':
        torch.ops._C.silu_and_mul(out['silu'],out['w13'])
    if what in ('full','w2'):
        assert engine.w2(*args,v['silu'],u[8],u[9],u[13],u[14],u[15],u[1],v['w2'],21,st)==0
    if what=='full':
        assert engine.combine(u[0],u[2],u[1],v['w2'],v['sum'],st)==0
def check(a,b):
    assert torch.equal(a['logical'],b['logical'])
    n=a['cnt'].item()
    assert n==b['cnt'].item()
    assert sorted(a['plan'][:n].tolist())==sorted(b['plan'][:n].tolist())
    for name in ['w13','silu','w2','sum']:
        assert a[name].isfinite().all() and torch.equal(a[name].view(torch.int16),b[name].view(torch.int16)),name
    return n
def test(k,tag,route,mix):
    variants={**{n:(n,'H9') for n in ORDERS},**{n:('H9',n) for n in KERNELS[1:]}}
    variants.update({o+'_'+m:(o,m) for o in ORDERS[1:] for m in ['single','ahead2']})
    streams=[torch.cuda.Stream(device=r) for r in range(2)]
    buffers={};inputs={};rows=[];details={};graphs={}
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            inputs[r]=load(k,tag,r)
            for name,(order,kernel) in variants.items():
                y=buffers[r,name]=alloc()
                fn=lambda:call(inputs[r],y,s,route[order],mix[kernel],'full')
                fn();s.synchronize()
                n=check(buffers[r,'H9'],y)
                details[r,name]=dict(k=k,gpu=r+3,variant=name,route=order,mix=kernel,unique=n,bitdiff=0)
            s.synchronize()
    for what in ('full','w13','w2'):
        chosen=list(variants) if what=='full' else KERNELS
        graphs.clear()
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                for name in chosen:
                    order,kernel=variants[name]
                    y=buffers[r,name]
                    fn=lambda:call(inputs[r],y,s,route[order],mix[kernel],what)
                    graphs[r,name]=graph(s,fn,8)
                    check(buffers[r,'H9'],y)
        ts=timing(streams,graphs,chosen,8)
        rows.extend(dict(k=k,operation=what,**v) for v in ts)
        for r in (0,1):
            for name in variants:
                rec=details[r,name]
                label=name if what=='full' else rec['mix']
                us,dt,wins=stats(ts,3+r,label)
                rec.update({what+'_us':round(us,5),what+'_delta_us':round(dt,5),what+'_wins':round(wins,4)})
    for t in details.values():
        print(k,t['gpu'],t['variant'],t['full_us'],t['full_delta_us'],t['full_wins'],flush=True)
    return rows,list(details.values())
def main():
    devices();OUT.mkdir(exist_ok=True)
    (OUT/'choice.json').unlink(missing_ok=True)
    torch.ops.load_library(str(ref/'.build/site/vllm/_C_stable_libtorch.abi3.so'))
    route,mix=libs()
    allrows=[];averages=[]
    for k,tag in [(128,'jsonedit'),(256,'diffedit'),(512,'last')]:
        ts,recs=test(k,tag,route,mix)
        allrows+=ts;averages+=recs
        write(OUT/'samples.csv',allrows);write(OUT/'results.csv',averages)
    # Only prefer exact, consistently faster candidates on both GPUs and all shapes.
    scores={}
    for name in sorted(set(r['variant'] for r in averages)):
        a=[r for r in averages if r['variant']==name]
        scores[name]=dict(median_delta_us=statistics.median(r['full_delta_us'] for r in a),
            minimum_delta_us=min(r['full_delta_us'] for r in a),minimum_win_rate=min(r['full_wins'] for r in a),
            route=a[0]['route'],mix=a[0]['mix'])
    eligible=[k for k,s in scores.items() if s['minimum_delta_us']>0 and s['minimum_win_rate']>=.6 and s['median_delta_us']>=.6]
    winner=max(eligible,key=lambda v:scores[v]['median_delta_us'],default='H9')
    dump(OUT/'choice.json',dict(selected=winner,scores=scores))
    print('H10.4',winner,scores[winner],flush=True)

if __name__=='__main__':main()
