"""Recover additional targets strictly from the committed part of one request and packet."""
import numpy as np
def extend(d):
    n=d['n'].astype(np.int64)
    assert 1<=len(d)<=32 and (n>0).all() and (n<=8).all()
    if not np.all(d['anchor'][1:]==d['gold'][np.arange(len(n)-1),n[:-1]-1]):
        raise ValueError('non-contiguous packet')
    idx,j=np.where(np.arange(8)[None,:]<n[:,None])
    path=d['path'][idx,j]
    if (path<0).any() or (path>=8).any():raise ValueError('invalid path')
    stop=np.cumsum(n)
    out=np.array(d,copy=True)
    # Retain n=8 for fully accepted windows, without training the eighth bonus slot.
    out['n']=np.maximum(n,np.minimum(7,stop[-1]-(stop-n)))
    rows,slot=np.where(np.arange(7)[None,:]<out['n'][:,None])
    linear=stop[rows]-n[rows]+slot
    src=idx[linear]
    col=j[linear]
    assert (src>=rows).all()
    out['path'][rows,slot]=slot
    out['gold'][rows,slot]=d['gold'][src,col]
    out['teacher'][rows,slot]=d['teacher'][src,path[linear]]
    return out,slot>=n[rows]
