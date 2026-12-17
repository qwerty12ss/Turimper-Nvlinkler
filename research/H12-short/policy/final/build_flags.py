from vocab import *
from lexicon21 import select21,prepare21
if __name__=='__main__':
    labels=np.asarray([script(i) for i in range(248320)],np.uint8)
    flags=HOME/'lexicon21.u8'
    flags.write_bytes(labels)
    print(hashlib.sha256(labels.tobytes()).hexdigest())
    for i,raw in enumerate(order):
        local=raw-124160*i
        print('rank',i,hashlib.sha256(local.tobytes()).hexdigest())
        for mode in (0,1,2,4,5):
            out,kind=select21(i,local,labels,mode,[])
            arr,slots=prepare21(out,i,[])
            assert np.array_equal(np.sort(out),np.sort(local))
            print(mode,'eligible',int((labels[raw]==1).sum()),'core',int((labels[out[:20480]+i*124160]==1).sum()),'active',int((labels[arr+i*124160]==1).sum()),'slots',int((labels[arr[slots]+i*124160]==1).sum()))
    for n in ('seo','scene'):
        d=task(n)
        path,=Path(os.environ['t']).glob(n+'-*')
        for rank,raw in enumerate(order):
            arr,slots=prepare21(raw-rank*124160,rank,d.prompt)
            maps=np.memmap(path/f'map{rank}.i32',dtype='i4',mode='r').reshape(-1,24576)
            print(n,rank, 'map[0] delta',int(np.count_nonzero(maps[0]!=arr)), 'map[-1] delta',int(np.count_nonzero(maps[-1]!=arr)))
