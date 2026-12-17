"""Chronological, fixed-prefix analysis. No test-time gold insertion into candidate selection."""
import os,sys,json,math,csv
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,'v2/src')
from h22_fit import *
from collections import defaultdict
ROW=np.dtype(ROW.descr[:-2])
assert ROW.itemsize==164816
t=torch
def bf(v):return v.bfloat16().float()
def fp(v):return v.half().float()
root=Path(Path('root').read_text().strip())
def samples():
    for line in open('results/traceWSP_11.jsonl'):
        r=json.loads(line)
        s=r['h22']
        path=root/r['tag']/'activation.bin'
        if not s['trained_windows']:continue
        d=np.memmap(path,dtype=ROW,mode='r')
        assert len(d)==s['trained_windows'] and s['publishes']==0 and s['source']=='empty'
        yield r,d
def moved(f,data,model):
    # Evaluate changes in residual units. Only the rounded state is available, so use a paired baseline.
    u=as_cpu(data['y'])*256
    co=as_cpu(data['coef']).repeat_interleave(16,-1)
    if model.bits&DOWN:
        a,b=fp(model.p['A']),fp(model.p['B'])
        y=fp((u+(u@a)@b/math.sqrt(RANK))/256)*256
    else:y=u
    def conv(v,c):
        weights=co+c
        out=v*weights[:,:,0]
        out[:,1:]+=v[:,:-1]*weights[:,1:,1]
        return out
    ds=conv(y,fp(model.p.get('C',f.c)))-conv(u,f.c)
    s=bf(as_cpu(data['state']))
    def norm(z):
        return fp(bf(z*t.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)*bf(f.norm)))
    return (norm(bf(s+ds))-norm(s))[:,1:]
def score(f,r,model,d):
    i,j,path,ids,gold,parent,hit,avail=fields(d)
    top=hit.any(1)
    h=as_cpu(d['h'][i,j])
    truth=as_cpu(d['teacher'][i,path])
    delta=moved(f,d,model)[i,j]
    labels=t.from_numpy(np.column_stack([ids,gold]))
    w=f.rows(labels)
    ref=dot_rows(w,truth)
    unary=as_cpu(d['unary'][i,j])
    old=t.cat([unary,dot_rows(w[:,-1:],h)],1)
    new=old+dot_rows(w,delta)
    for z in [ref,new,old]:z[top,-1]=-1e5
    cond=f.pre[parent,None]*f.post[ids]
    a=old[:,:16]+dot_rows(cond,h@f.p.T)
    b=new[:,:16]+dot_rows(cond,(h+delta)@fp(model.p.get('P',f.p)).T)
    y=t.from_numpy(hit.argmax(1))
    ok=t.from_numpy(avail)
    x=(a.argmax(-1)==y)&ok
    z=(b.argmax(-1)==y)&ok
    correct=t.from_numpy(np.where(top,hit.argmax(1),16))
    terms=(soft(ref)*(old.log_softmax(1)-new.log_softmax(1))).sum(-1)
    oldce=t.nn.functional.cross_entropy(old,correct,reduction='none')
    newce=t.nn.functional.cross_entropy(new,correct,reduction='none')
    result=defaultdict(int)
    for key,v in dict(rows=len(i),used=int(ok.sum()),gold_match=int((ref.argmax(1)==correct).sum()),base=int(x.sum()),new=int(z.sum()),
        early=int(((z.int()-x.int())*t.from_numpy(j<2)).sum()),won=int((z&~x).sum()),lost=int((x&~z).sum()),
        delta=int(z.sum()-x.sum()),dkd=float(terms.sum()),dce=float((newce-oldce).sum()),moved=int(delta.ne(0).any(1).sum()),
        sq=float(delta.square().mean(1).sum())).items():result[key]+=v
    return result
def run(f,bits,loss,rate,period=128):
    sessions={};projects={}
    total=defaultdict(float)
    for r,d in samples():
        project=r['project'];ss=(project,r['sid'])
        start=sessions.get(ss,projects.get(project))
        model=Learner(f,bits,rate,loss,start)
        active=Learner(f,bits,rate,loss,start)
        deferred=None
        for offset in range(0,len(d),PACK):
            if offset>period and (offset-PACK)%period==0:
                active.load(deferred)
            packet=d[offset:offset+PACK]
            for k,v in score(f,r,active,packet).items():total[k]+=v
            model.fit(packet)
            if (offset+PACK)%period==0:deferred=model.state()
        sessions[ss]=projects[project]=model.state()
    n=total['rows']
    assert n
    row=dict(bits=bits,loss=loss,rate=rate,period=period)
    row.update({k:int(total[k])for k in 'rows used gold_match base new early won lost delta moved'.split()})
    row.update(kd=total['dkd']/n,ce=total['dce']/n,rms=math.sqrt(total['sq']/n))
    print(*row.values(),flush=True)
    return row
if __name__=='__main__':
    f=Frozen();rows=[]
    for args in [(6,loss,rate) for loss in ['edge','rank','gap'] for rate in [.25,.5,1.]]+[(6,'soft',.5),(7,'gap',.5),(7,'edge',.5)]:
        rows.append(run(f,*args))
        with open('data/edge.csv','w') as fout:
            w=csv.DictWriter(fout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
