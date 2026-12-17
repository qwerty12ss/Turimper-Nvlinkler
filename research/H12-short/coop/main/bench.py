from pathlib import Path
import os,json,statistics,random,sys,ctypes as ct,csv
import torch
D=Path(__file__).parent.resolve()
ek=Path(os.environ['ek'])
assert (ek/'STOP').exists() and os.environ['CUDA_VISIBLE_DEVICES']=='3,4'
sys.path.insert(0,str(ek))
import coop75 as ref
P=ct.c_void_p
f=ct.CDLL(str(D/'new.so')).run
f.argtypes=[ct.POINTER(ref.Args),ct.c_int,ct.c_int,P]
f.restype=ct.c_int
opts=json.loads((D/'options.json').read_text())
def bench(rank,confirm=False):
    torch.cuda.set_device(rank)
    assert '2080 Ti' in torch.cuda.get_device_name() and torch.cuda.get_device_capability()==(7,5)
    torch.manual_seed(712+rank+8212*int(confirm))
    random.seed(183+47*rank)
    page=2304; pitch=13271040; npage=284; width=2051
    device='cuda'
    backing=torch.randint(0,256,(npage*pitch,),dtype=torch.uint8,device=device)
    def cache(j):
        return torch.as_strided(backing,(npage,page,1,256),(pitch,512,256,1),(j//2)*page*512+256*(j%2))
    out=torch.empty((16,8,8,256),dtype=torch.float32,device=device)
    lse=torch.empty((16,8,8),dtype=torch.float32,device=device)
    def make(seq,j,edge=-1):
        q=torch.randn((8,8,256),device=device,dtype=torch.half)
        k,v=cache(2*j),cache(2*j+1)
        ix=torch.randint(0,seq,(8,width+1),device=device,dtype=torch.int)
        ix[:4,:512]=ix[:1,:512].clone()
        ix[:,width]=width
        pages=torch.randperm(npage,device=device,dtype=torch.int)[:(seq+page-1)//page].reshape(1,-1)
        if edge>=0:
            counts=[[0,1,2,7,15,16,17,31],[2032,2033,2048,2049,2050,2051,2052,-2],[3,256,512,768,1024,577,1475,1819],[1]*8]
            if edge<4:ix[:,width]=torch.tensor(counts[edge],device=device)
            if edge==4:ix[:,:width]=-1
            if edge==5:pages[:,::3]=-1;pages[:,1::7]=npage
            if edge==6:ix[:,:width:3]=-1;ix[:,1:width:7]=seq+page
            if edge==7:ix[:,::5]=0;ix[:,1:width:3]=seq-1;ix[:,width]=2051
        args=ref.Args(q.data_ptr(),k.data_ptr(),v.data_ptr(),ix.data_ptr(),pages.data_ptr(),out.data_ptr(),lse.data_ptr(),q.stride(0),q.stride(1),ix.stride(0),width,page,npage,pages.shape[1],pitch,512,.0625*1.4426950408889634,1.)
        return (args,q,k,v,ix,pages)
    stream=torch.cuda.current_stream().cuda_stream
    def issue(data,u):
        if u<0:rc=ref.lib.cooperative(ct.byref(data[0]),16,stream)
        else:rc=f(ct.byref(data[0]),16,u,stream)
        if rc:raise RuntimeError(rc)
    ids=list(range(len(opts)))
    if confirm:ids=json.loads((D/'keep.json').read_text())
    bad={}
    def test(data):
        issue(data,-1)
        target=out.clone().view(torch.int);base=lse.clone().view(torch.int)
        diffs=[]
        for u in ids:
            out.fill_(float('nan'));lse.fill_(float('nan'))
            issue(data,u)
            diffs.append((target!=out.view(torch.int)).sum()+(base!=lse.view(torch.int)).sum())
        for u,count in zip(ids,torch.stack(diffs).tolist()):
            if count:bad[u]=count
    for edge in range(8):test(make(524288,edge,edge))
    for seq in (131072,262144,524288):
        for j in range(4):test(make(seq,j))
    print('EXACT',rank,len(ids)-len(bad),'/',len(ids),'excluded',bad,flush=True)
    ids=[u for u in ids if u not in bad]
    assert ids
    rows=[]
    for seq in (131072,262144,524288):
        datas=[make(seq,j) for j in range(10)]
        if confirm:
            for d in datas:test(d)
            assert not bad
        graphs={}
        for u in [-1]+ids:
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                for d in datas:issue(d,u)
            graphs[u]=g
            g.replay()
        start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        def timing(u,n=3):
            start.record()
            for _ in range(n):graphs[u].replay()
            end.record();end.synchronize()
            return start.elapsed_time(end)*1000/n
        for _ in range(16):timing(-1)
        raw={u:[] for u in ids}
        for rep in range(29 if confirm else 9):
            random.shuffle(ids)
            for u in ids:
                pair=[-1,u] if rep%2 else [u,-1]
                a={t:timing(t) for t in pair}
                raw[u].append((a[-1],a[u]))
        for u in ids:
            diffs=[a-b for a,b in raw[u]]
            rows.append(dict(rank=rank,seq=seq,u=u,baseline=statistics.median(a for a,b in raw[u]),trial=statistics.median(b for a,b in raw[u]),gain=statistics.median(diffs),wins=sum(x>0 for x in diffs),n=len(diffs)))
        print('TOP',seq,sorted([(round(r['gain'],2),r['u'],r['wins']) for r in rows if r['seq']==seq],reverse=True)[:5],flush=True)
    return rows
if __name__=='__main__':
    torch.set_num_threads(1)
    confirm='--confirm' in sys.argv
    rows=[]
    for rank in [0,1]:
        with torch.cuda.device(rank),torch.cuda.stream(torch.cuda.Stream(device=rank)):
            rows.extend(bench(rank,confirm))
        torch.cuda.empty_cache()
    with (D/('confirm.csv' if confirm else 'first.csv')).open('w') as f1:
        w=csv.DictWriter(f1,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    valid={r['u'] for r in rows}
    def score(i):
        group=[r for r in rows if r['u']==i]
        return min(r['gain'] for r in group) if len(group)==6 and all(4*r['wins']>=3*r['n'] for r in group) else -1
    best=sorted([u for u in valid if score(u)>0],key=score,reverse=True)[:6]
    print('WINNERS',[(u,round(score(u),2)) for u in best],flush=True)
    if not confirm:(D/'keep.json').write_text(json.dumps(best))
