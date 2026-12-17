from prompt import *
from collections import Counter
def evaluate(d):
    prompt=input_tokens(d.name)
    v=policy(40)
    b,z=predict(d,v,diag=True)
    words=np.r_[d.raw[0,2152],d.raw[:,2160:2168][np.arange(8)[None,:]<d.count[:,None]]]
    begin=np.r_[1,1+np.cumsum(d.count)[:-1]]
    valid=(z[:,:,0]>=0)&d.train[:,None]
    history=np.pad(words,(9,7),constant_values=-1)
    ends=begin[:,None]+np.arange(7)
    known=history[ends[:,:,None]+np.arange(1,9)]
    assert np.array_equal(words[ends[valid]],d.gz[valid])
    labels=d.gz[valid];h=known[valid];stop=z[:,:,2][valid]<0;miss=z[:,:,1][valid]<0
    rows=[]
    for n in (1,2,3,4,6,8):
        hist=np.ascontiguousarray(h[:,-n:]);keys=[a.tobytes() for a in hist]
        targets=set(keys)
        table={k:[] for k in targets}
        for size in (512,4096,16384,len(prompt)):
            src=prompt[-size:]
            windows=np.lib.stride_tricks.sliding_window_view(src,n+1)
            for k in targets:table[k].clear()
            for chunk in windows:
                key=chunk[:n].tobytes()
                if key in targets:table[key].append(chunk[-1])
            for mode in ('last','freq','unique','all'):
                votes={k:(seq[-1] if mode=='last' else Counter(seq).most_common(1)[0][0] if mode=='freq' else seq[0] if len(set(seq))==1 else -1) if seq else -1 for k,seq in table.items()}
                pred=np.array([votes[k] for k in keys]);hit=labels==pred;seen=pred>=0
                if mode=='all':
                    hit=np.array([j in table[k] for j,k in zip(labels,keys)])
                    seen=np.array([bool(table[k]) for k in keys])
                rows.append(dict(task=d.name,n=n,suffix=size,mode=mode,seen=int(seen.sum()),hit=int(hit.sum()),at_stop=int((seen&stop).sum()),stop_recovery=int((hit&stop).sum()),new_recovery=int((hit&miss).sum())))
    return rows
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene'):rows+=evaluate(Task(name))
    save('witness/next/prompt.csv',rows)
    for r in rows:
        if r['suffix'] in (512,16384) and r['mode']=='last' or r['suffix']>20000 and r['mode']=='all':print(*r.values())
