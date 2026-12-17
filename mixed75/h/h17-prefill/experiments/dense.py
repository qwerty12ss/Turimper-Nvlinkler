exec(open('score.py').read().split("with open('score.csv'")[0])
pre=load(X/'.build/libprefill.so','run_prefill',5,6)
sel=load(X/'pre9.so','pre9',3,3)
def one(width,rows,kind,out):
    page=576; kb=6635520;pages=(width+page-1)//page
    table=t.randperm(pages,dtype=t.int32,device='cuda')
    k=t.empty_strided((pages,page,128),(kb,128,1),device='cuda',dtype=t.float16)
    k.normal_()
    q=t.randn((rows,4,128),device='cuda',dtype=t.float16)
    vis=width-(t.arange(rows,0,-1,device='cuda',dtype=t.int32)//4)
    if kind=='ties':k.fill_(.25)
    z=t.empty(rows,width,device='cuda')
    m=t.empty(rows*1044,device='cuda',dtype=t.uint8)
    ids=t.empty(rows,512,device='cuda',dtype=t.int32)
    methods=['H17','C1','compact']
    # Pilot only. C2 later reduces pitch to fit the staging area in meta.
    work=t.empty_like(z)
    def run(method):
        if method=='H17':call(pre,q,k,table,vis,z,rows,width,kb,page,1,2)
        elif method=='C1':call(alt,q,k,table,vis,work,ids,m,z,rows,width,kb,page,3 if rows%32==0 else 1)
        else:
            call(alt,q,k,table,vis,z,ids,m,None,rows,width,kb,page,3 if rows%32==0 else 1)
            return
        call(sel,z,vis,ids,rows,width,1)
    z.zero_();run('H17');gold=z.clone();ref=ids.clone()
    for i in methods[1:]:
        z.zero_();ids.fill_(-9);run(i)
        if i=='C1':assert t.equal(z.view(t.int32),gold.view(t.int32))
        if not t.equal(ids,ref):
            print(width,rows,kind,i,'FAIL ids',int((ref!=ids).sum()),flush=True)
            return
    print(width,rows,kind,'exact',flush=True)
    stats={i:[] for i in methods}
    if kind!='rand':return
    for j in range(16):
        for i in rng.sample(methods,len(methods)):
            start,end=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(4):run(i)
            end.record();end.synchronize()
            ms=start.elapsed_time(end)/4
            if j>=3:stats[i].append(ms);out.writerow([width,rows,j-3,i,ms])
    for n,z in stats.items():
        print(n,round(st.median(z),5),'ms',round(100*(1-st.median(x/y for x,y in zip(z,stats['H17']))),2),'% saved',flush=True)
with open('dense.csv','w') as f:
    out=csv.writer(f);out.writerow(['width','rows','pair','method','ms'])
    for w in (8192,16384,24576,32768,40960,49152):
        one(w,min((16777216//w)//16*16,992),'rand',out)
        one(w,64,'ties',out)
