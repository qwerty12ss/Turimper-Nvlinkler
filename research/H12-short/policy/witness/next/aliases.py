from prompt import *
import struct
from functools import lru_cache
MODEL=Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-Dflash2/model.safetensors'
with MODEL.open('rb') as f:
    count=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(count))
def weights(key):
    x=header['candidate_selector.'+key]
    assert x['dtype']=='BF16'
    return np.memmap(MODEL,dtype='<u2',mode='r',offset=8+count+x['data_offsets'][0],shape=tuple(x['shape']))
P=weights('predecessor_codebook')
S=weights('successor_codebook')
def project(w,i):
    v=(w[i].astype(np.uint32)<<16).view(np.float32)
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-8)
@lru_cache(None)
def word(i):
    try:return tok.decode_single_token_bytes(int(i)).decode('utf-8','ignore').strip().casefold()
    except KeyError:return ''
def lexical(ids,n):
    result=[]
    for i in ids.reshape(-1):
        a=word(int(i))
        result.append((a[-n:] if n else a) if a else f'_invalid_{int(i)}')
    return np.asarray(result).reshape(ids.shape)
def measure(d):
    _,z=predict(d,policy(40),diag=True)
    mask=d.train[:,None]&(z[:,:,0]>=0)&(np.arange(d.n)>0)[:,None]
    t,dep=np.nonzero(mask)
    left=np.where(dep>0,d.gz[t,dep-1],d.raw[t,2152])
    gold=d.gz[t,dep]
    end=z[mask][:,2]<0
    missed=z[mask][:,1]<0
    prior_tree=d.raw[t-1,2016:2144].reshape(-1,8,16)
    q=prior_tree[:,:,10]
    y=d.raw[t-1,2144:2152]
    ages=prior_tree[:,:,9]-d.count[t-1,None]
    allowed=(ages>=0)&(left[:,None]!=q)
    raw=d.raw[t,:112].reshape(-1,7,16)[np.arange(len(t)),dep]
    labels=(y==gold[:,None])
    existing=z[mask][:,18]
    in16=(y[:,:,None]==raw[:,None,:]).any(-1)
    near=np.abs(ages-dep[:,None])
    sims={}
    for key,w in [('P',P),('S',S)]:
        a=project(w,left);b=project(w,q)
        sims[key]=(a[:,None,:]*b).sum(-1)
        sims['h'+key]=((a[:,None,:]<0)==(b<0)).mean(-1)
    sims['PS']=(sims['P']+sims['S'])/2
    rows=[]
    def line(key,usable,priority):
        ok=allowed&usable
        rank=np.where(ok,priority,-9999).argmax(-1)
        ix=(np.arange(len(t)),rank)
        on=ok.any(-1);hit=labels[ix]&on
        new=on&(existing<0)
        rows.append(dict(name=d.name,rule=key,n=len(t),opportunity=int((labels&ok&end[:,None]).any(-1).sum()),calls=int(on.sum()),hits=int(hit.sum()),at_stop=int((on&end).sum()),recover=int((hit&end).sum()),outside=int((hit&missed).sum()),new_calls=int(new.sum()),new_hits=int((new&hit).sum()),new_recover=int((new&hit&end).sum()),new_outside=int((new&hit&missed).sum())))
    line('any',True,-near)
    for n in (0,1,2,3):
        ab=lexical(left,n)[:,None]==lexical(q,n)
        line('letter'+str(n),ab,-near)
    for name,x in sims.items():
        cutoffs=[.0,.2,.3,.4,.5,.6,.7,.8,.9] if not name.startswith('h') else [.5,.55,.6,.65,.7,.75,.8,.85,.9]
        for c in cutoffs:
            line(f'{name}_{c}',x>=c,x)
            line(f'{name}pos_{c}',(x>=c)&(near==0),x)
            line(f'{name}16_{c}',(x>=c)&in16,x)
    return rows
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene'):rows+=measure(Task(name))
    save('witness/next/aliases.csv',rows)
    for s in rows:
        if s['name']=='scene' and s['rule'] in ('any','letter0','letter1','letter2','letter3','P_0.0','P_0.2','P_0.4','P_0.6','P_0.8','Ppos_0.2','Ppos_0.4','S_0.4','PS_0.4','hP_0.6','hP_0.7'):print(*s.values())
