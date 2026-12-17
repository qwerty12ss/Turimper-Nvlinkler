"""No device. Check intermediate reconstructions against actual TP2, same unmodified weights."""
import os,sys,json,numpy as np,csv,time
from pathlib import Path
if __name__=='__main__':assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(Path(__file__).parent/'src'))
from h22_fit import *
from h22_inner import *
def relative(a,b):return float((a-b).norm()/b.norm().clamp(min=1e-8))
def compare(f,data):
    x=as_cpu(data['x'])
    pre=as_cpu(data['pre'])
    co=as_cpu(data['coef'])
    z=taps(x,pre,f.i)
    g,u=swiglu(z,f,True)
    p=bf(bf(g*g.sigmoid())*u)
    y=torch.zeros((len(data)*8,DIM))
    for j in (0,3072):
        part=p[:,j:j+3072]@f.down[:,j:j+3072].T
        y+=part
    y=y.view_as(x)
    observed=as_cpu(data['y'])*256
    assert torch.isfinite(y).all() and torch.isfinite(observed).all()
    return dict(pre=relative(hf(x@f.j.T),pre.flatten(2)),post=relative(hf(x@f.d.T),co.flatten(2)),y=relative(y,observed),
        cosine=float(t.nn.functional.cosine_similarity(y,observed,dim=2).mean()),x_rms=float(x.square().mean().sqrt()),
        y_rms=float(observed.square().mean().sqrt()))
def samples(label):
    root=Path(Path('root').read_text().strip())
    for line in open('results/'+label+'WSP_11.jsonl'):
        r=json.loads(line)
        s=r['h22']
        path=root/r['tag']/'activation.bin'
        if not s['trained_windows']:continue
        d=np.memmap(path,dtype=ROW,mode='r')
        assert len(d)==s['trained_windows'] and s['publishes']==0 and s['source']=='empty'
        yield r,d
if __name__=='__main__':
    f=Frozen();f.need_mlp()
    rows=[]
    for r,q in samples(sys.argv[1]):
        d=q[::16]
        result=compare(f,d)
        rows.append(dict(idx=r['idx'],windows=len(d),**result))
    with open('data/recon-'+sys.argv[1]+'.csv','w') as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for k in result:
        print(k,np.percentile([r[k] for r in rows],[0,50,100]))
    assert all(r['pre']<.01 and r['post']<.01 and r['y']<.05 and r['cosine']>.995 for r in rows)
