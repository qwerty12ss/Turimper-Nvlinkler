"""Measure H15 tree replay on the original sequence of window starts."""
import sys,os,csv
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,os.environ['T']+'/src')
from rank import samples,np
tmp=Path(Path('root').read_text().strip())
assert tmp.name.startswith('d2cost.') and tmp.parent==Path('/dev/shm')
tags=['ref','head8','head32','head8small','head32small','edge8','edge32','edge8small','edge32small']
def save(name,rows):
    with open('data/'+name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
rows=[]; tree=[]; control=[]
for d in samples(['test','hold','train']):
    if d.name=='ledger':continue
    matrix=np.load(tmp/(d.name+'-replay.npy'),mmap_mode='r')
    n=int(d.mask.sum())
    assert matrix.shape==(len(tags),n,2016)
    actual=d.accept[:n]
    assert np.array_equal(d.replay()[:n,0],actual)
    i,j=np.where(np.arange(7)[None,:]<=actual[:,None])
    gold=d.gold[i,j]
    orig=d.cand[i,j]
    old=orig==gold[:,None]
    for tag,a in zip(tags,matrix):
        raw=d.raw.copy()
        raw[:n,:2016]=a
        cand=a[:,:112].reshape(n,7,16)[i,j]
        sel=cand==gold[:,None]
        acc=d.replay(raw=raw)[:n,0]
        if tag=='ref':
            ref=sel;replay=acc
            same=(cand==orig)
            control.append(dict(group=d.group,name=d.name,rows=len(i),windows=n,orig_taken=actual.sum(),ref_taken=replay.sum(),acc_mismatch=(actual!=replay).sum(),top1_id_mismatch=(~same[:,0]).sum(),top16_set_mismatch=(np.sort(orig)!=np.sort(cand)).any(1).sum(),top16_hit_mismatch=(old.any(1)!=ref.any(1)).sum(),missing_vocab=(~d.present[i,j]).sum()))
        if tag.startswith('edge'):assert np.array_equal(sel,ref)
        assert np.array_equal(replay[:32],acc[:32])
        for group,mask in [('all',i>=0),('stop',j==actual[i]),('first',j==0),('late',i>=n//2),('early',i<n//2)]:
            row=dict(group=d.group,name=d.name,arm=tag,split=group,rows=mask.sum())
            for k in (1,16):
                x,y=ref[mask,:k].any(1),sel[mask,:k].any(1)
                row.update({f'ref{k}':x.sum(),f'new{k}':y.sum(),f'wins{k}':(y&~x).sum(),f'losses{k}':(x&~y).sum()})
            if not tag.startswith('edge'):rows.append(row)
        for group,mask in [('all',slice(None)),('early',slice(None,n//2)),('late',slice(n//2,None))]:
            x,y=replay[mask],acc[mask]
            tree.append(dict(group=d.group,name=d.name,arm=tag,split=group,windows=len(x),taken=x.sum(),new=y.sum(),delta=(y-x).sum(),improved=(y>x).sum(),worse=(y<x).sum(),gained=(y-x).clip(min=0).sum(),lost=(x-y).clip(min=0).sum(),pp=round(100*(y-x).sum()/(7*len(x)),6)))
        print(d.name,tag,(acc-replay).sum(),flush=True)
save('head.csv',rows)
save('tree.csv',tree)
save('control.csv',control)
