"""One CPU, frozen TP2 trace, test denser gradients in I/J/G. No CUDA, no inference hooks."""
from pathlib import Path
import os,sys,math,statistics,collections,time,csv,json
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).parent/'src'))
import h22_fit as fit
from h22_inner import bf,hf,taps,pack13
import numpy as np
import torch as t
assert t.get_num_threads()==1
# The older trace ends before the two fields for attention.
ROW=np.dtype(fit.ROW.descr[:-2])
assert ROW.itemsize==fit.ROW.fields['r'][1]
bits=fit.GATE|fit.FIRST|fit.INPUT
strides=(16,4,1)
def trace():
    root=Path(Path('root').read_text().strip())
    for line in open('results/tracebWSP_11.jsonl'):
        r=json.loads(line);meta=r['h22']
        if not meta['trained_windows']:continue
        d=np.memmap(root/r['tag']/'activation.bin',dtype=ROW,mode='r')
        assert len(d)==meta['trained_windows'] and meta['publishes']==0 and meta['source']=='empty'
        yield r,d
def mlp(f,x,pre,co,model):
    if model is not None:
        p=model.p
        diff=pack13(p['J']).float()-f.j
        pre=hf(pre+(x@diff.T).reshape_as(pre))
        base=hf(p['I'])
    else:base=f.i
    z=taps(x,pre,base)
    inp=hf(hf(z.flatten(0,1))/32)
    g=hf(inp@f.gate.T)*32
    u=hf(inp@f.up.T)*32
    if model is not None:
        g=hf(g*hf(p['G'][0]))
        u=hf(u*hf(p['G'][1]))
    g,u=bf(g),bf(u)
    h=bf(bf(g*g.sigmoid())*u)
    y=sum(h[:,j:j+3072]@f.down[:,j:j+3072].T for j in (0,3072))
    return taps(hf(y.reshape_as(x)/256)*256,co,f.c)
def scores(f,active,d,metrics):
    i,j,path,ids,gold,parent,hit,avail=fit.fields(d)
    top=t.from_numpy(hit.any(1))
    use=t.from_numpy(avail)
    x,pre,co,state=(fit.as_cpu(d[k]) for k in ('x','pre','coef','state'))
    h=fit.as_cpu(d['h'][i,j])
    unary=fit.as_cpu(d['unary'][i,j])
    cond=f.pre[parent,None]*f.post[ids]
    a=unary+fit.dot_rows(cond,h@f.p.T)
    pick=t.from_numpy(hit.argmax(1))
    good=(a.argmax(-1)==pick)&use
    words=f.rows(t.from_numpy(ids))
    y=mlp(f,x,pre,co,None)
    def norm(z):
        z=bf(z)
        return hf(bf(z*t.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)*bf(f.norm)))
    def ce(b):
        return float(t.nn.functional.cross_entropy(b[use],pick[use],reduction='sum'))
    initial=ce(a)
    for stride,learner in active.items():
        dy=mlp(f,x,pre,co,learner)-y
        if not learner.t['J']:assert not dy.any()
        delta=(norm(state+dy)-norm(state))[i,j+1]
        b=unary+fit.dot_rows(words,delta)+fit.dot_rows(cond,(h+delta)@f.p.T)
        assert t.isfinite(b).all()
        changed=(b.argmax(-1)==pick)&use
        m=metrics[stride]
        m.update(dict(windows=len(d),rows=len(i),eligible=int(use.sum()),outside=int((~top).sum()),
            baseline=int(good.sum()),hits=int(changed.sum()),won=int((changed&~good).sum()),
            lost=int((good&~changed).sum()),first2=int(((changed.int()-good.int())*t.from_numpy(j<2)).sum()),
            delta_ce=ce(b)-initial,moved=int(delta.ne(0).any(1).sum())))
def report(metrics,fit_ms,targets):
    out=[]
    for stride in strides:
        q=metrics[stride];ms=fit_ms[stride]
        row=dict(stride=stride,bits=bits,**q,sampled=targets[stride],net=q['won']-q['lost'],
            ce_mean=q['delta_ce']/q['eligible'],fit_s=sum(ms)/1000,median_ms=statistics.median(ms),
            p95_ms=float(np.percentile(ms,95)),slow_packets=sum(x>448 for x in ms),packets=len(ms))
        assert q['baseline']+row['net']==q['hits']
        out.append(row)
    data=Path('data/density.csv')
    tmp=data.with_suffix('.tmp')
    with tmp.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=out[0],lineterminator='\n');writer.writeheader();writer.writerows(out)
    tmp.replace(data)
    for r in out:print(r,flush=True)
@t.inference_mode()
def main():
    original=fit.earlier
    f=fit.Frozen();f.need_mlp()
    sessions={};projects={}
    metrics=collections.defaultdict(collections.Counter)
    ms=collections.defaultdict(list);counts=collections.Counter()
    start=time.monotonic()
    for r,d in trace():
        models={};active={};pending={}
        for stride in strides:
            key=(stride,r['project'])
            data=sessions.get((key,r['sid']),projects.get(key))
            models[stride]=fit.Learner(f,bits,.5,'edge',data)
            active[stride]=fit.Learner(f,bits,.5,'edge',data)
        for offset in range(0,len(d),fit.PACK):
            group=d[offset:offset+fit.PACK]
            if offset>128 and (offset-fit.PACK)%128==0:
                for s in strides:active[s].load(pending[s])
            scores(f,active,group,metrics)
            for s in strides:
                def dense(*args,step,turn,**kwargs):
                    assert step==16
                    counts[s]+=len(range(turn%min(len(group),s),len(group),s))
                    return original(*args,step=s,turn=turn,**kwargs)
                fit.earlier=dense
                try:models[s].fit(group)
                finally:fit.earlier=original
                ms[s].append(models[s].times[-1])
                if (offset+fit.PACK)%128==0:pending[s]=models[s].state()
        for s in strides:
            key=(s,r['project'])
            sessions[key,r['sid']]=projects[key]=models[s].state()
        print('density',r['idx'],metrics[1]['windows'],round(time.monotonic()-start,2),flush=True)
    for m in metrics.values():
        assert m['windows']==3075 and m['rows']==13481 and m['baseline']==10892 and m['eligible']==12529
    assert counts[1]==3075
    report(metrics,ms,counts)
if __name__=='__main__':main()
