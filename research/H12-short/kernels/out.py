"""Output packing. Use the timed H12 cache+sum combination as the direct baseline throughout."""
from bench import *
import bench as B
import sys
import cross
orig=B.run
oldverify=B.verify
@dataclass(frozen=True)
class Layout(Variant):
    warp:int=12
    restore:int=0

def parms(v):
    assert isinstance(v,Layout)
    choice=v.sumchoice+100000*v.restore
    return (v.warp,choice)

def dispatch(x,y,stt,v,part,trace=False):
    if not isinstance(v,Layout):
        return orig(x,y,stt,v,part,trace)
    candidate=y['w2']
    if part in ('full','tail'):
        orig(x,y,stt,v,'join',trace)
    if part=='full':
        orig(x,y,stt,v,'w13',trace)
        torch.ops._C.silu_and_mul(y['act'],y['w13'])
    if part=='tail':
        # The independent padding tests feed original-layout Y, including NaNs outside valid slots.
        candidate=y['w2'].view(64,32,8,8).transpose(-1,-2).contiguous().view(64,2048)
    d,off,backup=x
    p=[t.data_ptr() for t in d];b={k:z.data_ptr() for k,z in y.items()}
    w,c=parms(v)
    if part in ('full','w2'):
        check(down(b['plan'],b['cnt'],p[3],off,b['act'],p[8],p[9],p[13],p[14],p[15],p[1],b['w2'],w,stt))
        y['w2']._h12_swap=True
    if part in ('full','sum','tail'):
        check(restore(p[0],p[2],b['logical'],b['cnt'],p[1],candidate.data_ptr(),b['sum'],c,stt))

def exact(a,b,phase='full'):
    if phase=='full' and getattr(b['w2'],'_h12_swap',False):
        b=dict(b,w2=b['w2'].view(64,32,8,8).transpose(-1,-2).contiguous().view(64,2048))
    return oldverify(a,b,phase)
def main():
    global down,restore
    out=Path(sys.argv[1])
    streams=B.init('mem')
    lib=ct.CDLL(str(BASE/'out.so'))
    down=B.op(lib,'w2layout',[P]*3+[I]+[P]*8+[I,P])
    restore=B.op(lib,'sumlayout',[P]*7+[I,P])
    B.run=dispatch;B.verify=exact
    # Label H11K is internal to the common timer. Throughout this comparison it denotes H11K plus mask_2x128 and both cache hints.
    ref=Variant('H11K',3,6,22128)
    vs=[ref]
    for restore_id in (0,1,2):
        for width,block in [(1,128),(2,64),(2,128),(4,32),(4,64)]:
            name=f'w12_r{restore_id}_{width}x{block}'
            vs.append(Layout(name,3,0,20000+1000*width+block,12,restore_id))
    for w in [1,2,4,11,14]:vs.append(Layout(f'w{w}_r0_2x128',3,0,22128,w,0))
    print('Control = sum12 22128, W13 3, W2 6',flush=True)
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            B.edges(s,[Variant()]+vs[1:])
    checks=[];timing=[];pairs=[Pair(key,streams,vs,checks) for key in ORDER]
    csvfile(out/'layout-checks.csv',checks)
    for pair in pairs:
        timing.extend(pair.test([ref]+[v for v in vs[1:] if v.sumchoice==22128 and v.restore==0],'w2',11,8,6,1691,'screen'))
        timing.extend(pair.test([ref]+[v for v in vs[1:] if v.warp==12],'sum',11,32,12,1692,'screen'))
        timing.extend(pair.test(vs,'full',9,8,6,1693,'screen'))
        csvfile(out/'screen-raw.csv',timing)
        print('Screened',pair.k,flush=True)
    summary0=summary(timing);csvfile(out/'screen.csv',summary0)
    full=scores(summary0,'full','screen')
    w2=scores(summary0,'w2','screen')
    sm=scores(summary0,'sum','screen')
    score=lambda d:d['median']+.20*d['floor']
    pick=max((v for v in vs[1:] if v.name in sm),key=lambda v:score(sm[v.name]))
    warp=max((v for v in vs[1:] if v.name in w2),key=lambda v:score(w2[v.name])).warp
    combo=Layout(f'w{warp}_r{pick.restore}_{pick.sumchoice%10000//1000}x{pick.sumchoice%1000}',3,0,pick.sumchoice,warp,pick.restore)
    short=[ref]+sorted(vs[1:],key=lambda v:score(full[v.name]),reverse=True)[:2]
    if combo not in short:short.append(combo)
    print('Selected for rotating replay',short,flush=True)
    direct=cross.measure(streams,cross.snapshots(streams),short,dispatch,exact,out,11)
    sc={}
    for v in short[1:]:
        data=[r for r in direct if r['variant']==v.name]
        assert len(data)==18
        sc[v.name]=dict(median=st.median(r['saved_us'] for r in data),floor=min(r['saved_us'] for r in data),
            positive=sum(r['saved_us']>0 for r in data),wins=sum(r['wins'] for r in data),rounds=sum(r['rounds'] for r in data),codes=parms(v))
    ok=[v for v,a in sc.items() if a['median']>=6 and a['positive']>=15 and a['floor']>=-5 and a['wins']>=133]
    chosen=max(ok,key=lambda key:sc[key]['median'],default='unchanged')
    (out/'choice.json').write_text(json.dumps(dict(baseline=vars(ref),scores=sc,selected=chosen),indent=2))
    print('Result',chosen,flush=True)
if __name__=='__main__':main()
