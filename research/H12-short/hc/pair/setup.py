from pathlib import Path
d=Path(__file__).parent.resolve()
orig=d.parent/'next'
s=(orig/'bench.py').read_text().replace('er4','er5').replace('alt.so','pair.so')
s=s.replace('import p13','').replace('p=ref.ptr','''p=ref.ptr
lib.p13codec.argtypes=ref.codec.argtypes
def pack(w):
    n,k=w.shape
    out=w.new_empty(n,k*13//16)
    bad=w.new_zeros((1,),dtype=torch.int32)
    ref.check(lib.p13codec(0,p(w),p(out),n,k,p(bad),ref.stream()))
    assert not bad.item()
    x=torch.empty_like(w)
    ref.check(lib.p13codec(1,p(out),p(x),n,k,None,ref.stream()))
    equal(x,w)
    return out''')
i=s.index('        dp,upk=p13.pack')
j=s.index("    print('EXACT",i)
s=s[:i]+'''        bad=d.new_zeros((1,),dtype=torch.int32)
        oldd,oldu=ref.xpack(d,bad),ref.xpack(u,bad)
        assert not bad.item()
        dp,upk=pack(d),pack(u)
        z=down(x,oldd,-1);lo,inj=ref.finish(z)
        assert torch.isfinite(lo).all()
        ans=up(lo,oldu,x,-1,True)
        for t in range(len(modes['down'])):
            equal(down(x,dp,t),z)
        for t in range(len(modes['up'])):
            l,j=finish(z,t)
            equal(l,lo);equal(inj,j)
            for a,b in zip(ans,up(l,upk,x,t,True)):equal(a,b)
            equal(ans[0],up(l,upk,x,t))
        rows.append((x,dp,upk,oldd,oldu,z))
''' + s[j:]
s=s.replace('x,dp,upk,w4,z=row','x,dp,upk,oldd,oldu,z=row').replace('z=down(x,dp,i)','z=down(x,oldd if i<0 else dp,i)').replace('return up(lo,permw(upk,w4,k),x,k)','return up(lo,oldu if k<0 else upk,x,k)')
s=s.replace("if sys.argv[1]=='first':\n        for name", "if True:\n        for name")
s=s.replace("if f.exists() and sys.argv[1]=='verify':", """if True:
        opts={}
        for name,k in [('down','dn'),('up','up')]:
            def med(i):return st.median(r['saved'] for r in stats if r['phase']==name and r[k]==i)
            opts[name]=sorted(range(len(modes[name])),key=med,reverse=True)[:3]
        print('SHORT',rank,opts,flush=True)
""").replace('        opts=json.loads(f.read_text())','')
s=s.replace("opts['down']+[-1] for u in opts['up']+[-1]", "opts['down'] for u in opts['up']")
s=s.replace('rows[::4]', 'rows[::5]').replace("range(3):tour(rows[t::3],'full',options,17,t+1)", "range(3):tour([row for n,row in enumerate(rows) if n%5 and n%3==t],'full',options,13,t+1)")
s=s[:s.index("    if sys.argv[1]=='first':")]+'''
    data=[list(csv.DictReader(open(home/f'pair-{i}.csv'))) for i in [0,1]]
    out=[]
    for i in range(len(modes['down'])):
        for j in range(len(modes['up'])):
            subset=[[x for x in r if x['phase']=='full' and int(x['dn'])==i and int(x['up'])==j] for r in data]
            if any(len(r)!=39 for r in subset):continue
            worst=min(sum(float(x['saved'])>0 for x in r) for r in subset)
            gain=min(st.median(81*float(x['saved'])/int(x['layers']) for x in r) for r in subset)
            out.append((round(gain,4),worst,i,j))
    print('PAIR',sorted(out,reverse=True),flush=True)
    (home/'result.json').write_text(json.dumps(sorted(out,reverse=True)))
'''
compile(s,'bench.py','exec')
(d/'bench.py').write_text(s)
