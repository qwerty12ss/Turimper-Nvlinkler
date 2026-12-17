from sweep import *
alt=load(B/'index.so','run',8,5)
dense=load(B/'index.so','dense',6,4)
new=load(B/'c3.so','run',8,5)
dn=load(B/'c3.so','dense',6,4)
def bench(w,n,kind,out):
    vis=w-t.arange(n,0,-1,device='cuda',dtype=t.int32)//4
    q=t.randn(n,4,128,device='cuda',dtype=t.float16)
    if kind=='ties':q.zero_()
    ids=t.empty(n,512,device='cuda',dtype=t.int32)
    z=buf[:n*w].view(n,w)
    compact=w>=49152
    def run(i):
        if not compact:
            call([dense,dn][i],q,k,table,vis,z,m,n,w,kb,page)
            call(sel,z,vis,ids,n,w,1)
        else:
            call(alt if not i else new,q,k,table,vis,z,ids,m,None,n,w,kb,page,4 if i==2 else 3)
    methods=range(3 if compact else 2)
    z.zero_();run(0)
    gold=ids.clone();scores=z.clone();meta=m[:n*16].clone()
    for i in methods:
        z.zero_();ids.fill_(-9);run(i)
        assert t.equal(gold,ids)
        if compact:assert t.equal(meta,m[:n*16]),'thresholds'
        else:assert t.equal(scores.view(t.int32),z.view(t.int32))
    if kind=='ties':return
    stats=[[] for i in methods]
    for j in range(25):
        for i in rng.sample(list(methods),len(methods)):
            a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            a.record()
            for u in range(6):run(i)
            b.record();b.synchronize()
            ms=a.elapsed_time(b)/6
            if j>=4:stats[i].append(ms);out.writerow([w,n,j-4,i,ms])
    print(w,n,[round(st.median(x),5) for x in stats],flush=True)
with open('c3.csv','w') as f:
    out=csv.writer(f);out.writerow(['width','rows','pair','method','ms'])
    for w in [4608,16384,32768,48384,49536,65536,98304,130176]:
        for tp in ['ties','rand']:bench(w,(16777216//w//16)*16 if tp=='rand' else 48,tp,out)
