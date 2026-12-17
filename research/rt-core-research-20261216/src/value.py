"""Offline diagnostic, causal inputs only. Root label is observed for every completed earlier window."""
import csv,json
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1]
root=Path((base.parent/'H17-draft/root').read_text().strip())
rows=[]
for group in ['train','test','hold']:
    for path in sorted(root.glob(group+'-*-*-18')):
        m=np.load(path/'r0.npz')
        out=np.asarray(json.loads((path/'ids.json').read_text()))
        c=m['count'].ravel()
        beg=np.cumsum(c)-c
        n=(beg+7<len(out)).sum()
        if n<=512:continue
        pos=beg[:n]
        assert (m['path'][:n,0]==0).all()
        assert np.array_equal(m['ids'][:n,0],out[pos])
        gold=m['target'][:n,0]
        assert np.array_equal(gold,out[pos+1])
        new=(c[:n]==1)&(gold[:,None]!=m['candidates'][:n,0,:]).all(1)
        x=m['hidden'][:n,0].astype('d')
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        a=x[:512]-x[:512].mean(0)
        _,u=np.linalg.eigh(a@a.T)
        q=np.linalg.qr(a.T@u[:,-32:][:,::-1])[0]
        y=x@q[:,:3]
        ii=np.arange(512,n)
        pred={}
        timing={}
        for i in range(512,n,128):
            j=ii[i-512:i-512+128]
            prev=j[:,None]-np.arange(1,513)
            sims=x[j]@x[i-512:i+len(j)].T
            sims=sims[np.arange(len(j))[:,None],prev-(i-512)]
            true=np.argmax(sims,axis=1)
            err=(y[j,None]-y[prev])**2
            d=err.sum(2)
            sel=np.argpartition(d,15)[:,:16]
            shortlist=sel[np.arange(len(j)),np.take_along_axis(sims,sel,axis=1).argmax(1)]
            for label,idx in [('pc2',err[:,:,:2].sum(2).argmin(1)),('pc3',d.argmin(1)),('pc3_then16',shortlist),('full',true)]:
                pred.setdefault(label,[]).extend(prev[np.arange(len(j)),idx])
        by_method={label:gold[idx] for label,idx in pred.items()}
        uni=[];suf=[]
        cache={}
        # Use the known output up through the current root, including earlier accepted positions.
        end=0
        for j in ii:
            p=pos[j]
            while end<p:
                for k in (1,2,4,6,8):
                    if end+1>=k:cache[tuple(out[end+1-k:end+1])]=(end,out[end+1])
                end+=1
            def guess(lengths):
                for k in lengths:
                    hit=cache.get(tuple(out[p+1-k:p+1]))
                    if hit and hit[0]>=pos[j-512]:return hit[1]
                return -1
            uni.append(guess([1]))
            suf.append(guess([8,6,4,2]))
        by_method.update(last1=np.array(uni),suffix=np.array(suf))
        by_method['linear']=m['linear'][ii,0]
        goal=gold[ii];miss=new[ii];suffix_hit=goal==by_method['suffix']
        for name,val in by_method.items():
            ok=val==goal
            rows.append(dict(group=group,case=path.name.split('-')[2],method=name,windows=len(ii),hit=int(ok.sum()),
                same_nn=int(np.sum(np.asarray(pred[name])==np.asarray(pred['full']))) if name in pred else '',
                stopped=int((c[ii]==1).sum()),stop_hits=int((ok&(c[ii]==1)).sum()),outside=int(miss.sum()),
                found=int((ok&miss).sum()),extra=int((ok&miss&~suffix_hit).sum()),available=int((val>=0).sum())))
with (base/'data/value.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
for lab in by_method:
    print(lab,{k:sum(r[k] or 0 for r in rows if r['method']==lab) for k in list(rows[0])[3:]})
