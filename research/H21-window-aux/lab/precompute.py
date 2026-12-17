from segments import *
for k in (128,256,512):
    seq=np.load(C.PERF/f'tp2-sm75-1213/T{k}/routes.npy').astype('i4')
    for count,both in [(0,False),(0,True),(6,True)]:
        extra=setall(count,both); m=C.seed()
        mp=np.zeros((len(seq),40,64),dtype='i4')
        for i,step in enumerate(seq):
            _,mp[i]=C.step(m,step)
        assert mp.min()>=0 and mp.max()<256
        np.savez(folder/f'all-{k}-{extra}.npz',initial=C.seed(),after=m,logical=mp.astype('u1'))
        print(k,extra,m[C.IDX,C.STAT+2].sum(),flush=True)
