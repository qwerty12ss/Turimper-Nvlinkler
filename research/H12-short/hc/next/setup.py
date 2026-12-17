from pathlib import Path
import os,json
d=Path(__file__).parent.resolve()
s=(d.parent/'fixed/bench.py').read_text()
s=s.replace("os.environ['er3']","os.environ['er4']").replace("home/'hcx.so'","home/'alt.so'")
s=s.replace('p=ref.ptr','''p=ref.ptr
modes=json.loads((home/'modes.json').read_text())
lib.finishx.argtypes=[C.c_void_p]*3+[C.c_int,C.c_int,C.c_void_p]
def finish(z,u):
    if u<0 or not modes['up'][u][2]:return ref.finish(z)
    lo=z.new_empty((8,256));inj=z.new_empty((8,4)) if z.shape[-1]>256 else None
    ref.check(lib.finishx(p(z),p(lo),p(inj),z.shape[-1],2,ref.stream()))
    return lo,inj
def unpermute(x,u):
    if u<0 or not modes['up'][u][2]:return x
    return x.view(8,8,4,4,2).permute(1,0,3,2,4).contiguous().view_as(x)
def permw(up,w4,u):
    return w4 if u>=0 and modes['up'][u][0]=='up4' else up''')
a=s.index('        db,ub=ref.pack(d),ref.pack(u)')
b=s.index("    print('EXACT",a)
s=s[:a]+'''        permuted=u.view(4,512,4,256).permute(1,0,2,3).contiguous().view_as(u)
        w4=p13.pack(permuted)
        z=down(x,dp,-1);lo,inj=ref.finish(z)
        assert torch.isfinite(lo).all()
        ans=up(lo,upk,x,-1,True)
        for t in range(len(modes['down'])):
            parts=down(x,dp,t)
            equal(parts,z)
        for t in range(len(modes['up'])):
            l,j=finish(z,t)
            equal(unpermute(l,t),lo);equal(inj,j)
            u1=permw(upk,w4,t)
            for a,b in zip(ans,up(l,u1,x,t,True)):equal(a,b)
            equal(ans[0],up(l,u1,x,t))
        rows.append((x,dp,upk,w4,z))
''' + s[b:]
a=s.index('    for scale in')
b=s.index('    def graph(seq',a)
s=s[:a]+'''    def step(row,i,k,phase):
        x,dp,upk,w4,z=row
        if phase!='up':
            z=down(x,dp,i)
            if phase=='down':return z
        lo,_=finish(z,k)
        return up(lo,permw(upk,w4,k),x,k)
''' + s[b:]
s=s.replace("""    for name in ['down','up']:
        tour(rows[::4],name,[(j,-1) for j in range(16)] if name=='down' else [(-1,j) for j in range(8)],9,0)""","""    if sys.argv[1]=='first':
        for name in ['down','up']:
            tour(rows[::4],name,[(j,-1) for j in range(len(modes[name]))] if name=='down' else [(-1,j) for j in range(len(modes[name]))],7,0)""")
s=s.replace("if f.exists():","if f.exists() and sys.argv[1]=='verify':")
s=s.replace("[('down','dn',16),('up','up',8)]","[('down','dn',len(modes['down'])),('up','up',len(modes['up']))]")
s=s.replace('saved(i)>.75','saved(i)>.4')
compile(s,'bench.py','exec')
(d/'bench.py').write_text(s)
