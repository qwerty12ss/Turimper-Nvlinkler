from pathlib import Path
src=Path('src/qsa.py').read_text()
src=src[:src.index('with open(out/\'uniform')]+src[src.index('rng=np.random'):]
src=src[:src.index('    R=np.linalg.norm(delta')]+'''    xy2=np.einsum('ij,ij->i',delta[:,:2],delta[:,:2])
    rem2=np.einsum('ij,ij->i',delta[:,2:],delta[:,2:])
    ps=c@s[:,:2].T
    empty=np.all((scores<tau).reshape(-1,B*Q),axis=1)
    for it in range(8):
     beta=2.**(-it)
     R=np.sqrt(xy2+beta**2*rem2).reshape(-1,B).max(axis=1)
     magB=np.sqrt((s[:,:2]**2).sum(axis=1)+(s[:,2:]**2).sum(axis=1)/beta**2)
     h=(np.repeat(tau,15)-ps)/magB[None,:]
     skip=R<h.min(axis=1)
     equivalent=np.all(ps+R[:,None]*magB<np.repeat(tau,15),axis=1)
     bad=int(np.sum(skip&~empty));same=int(np.all(skip==equivalent))
     assert same and not bad
     w.writerow([case,seed,e,spread,B,empty.mean()*100,skip.mean()*100,same,bad,np.median(R),np.median(tau),beta])
   f.flush()
'''
exec(compile(src.replace('qsa-oracle.csv','ellipsoid.csv').replace("'median_theta']","'median_theta','beta']"),'ellipsoid-run','exec'))
