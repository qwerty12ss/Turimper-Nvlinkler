"""Exact W13+SiLU, only on the short SM75 path. All reference math is the installed SM75 op."""
from bench import *
import bench as B
import sys
import cross
from gen_merge import variants
from dataclasses import dataclass
orig=B.run
SCREEN=(12850,25680,51220)
@dataclass(frozen=True)
class Combined(Variant):
    fused:int=0

def setup():
    global streams,ref,auditor,united
    streams=init('mem')
    rate=ct.CDLL(str(BASE/'rate.so'))
    B.m13=op(rate,'w13rate',[P]*3+[I]+[P]*8+[I,P])
    code=json.loads((BASE/'rate-results/choice.json').read_text())
    assert code['selected']=='free_share_s1' and code['scores'][code['selected']]['code']==111
    ref=Combined('H11K',111,6,22128)
    lib=ct.CDLL(str(BASE/'merge.so'))
    auditor=op(lib,'audit_activation',[P,P,P,I,I,P])
    united=op(lib,'merge13_call',[P]*3+[I]+[P]*9+[I,P])
def exhaustive(out):
    global tables
    rows=[]
    tables={}
    for r,s in enumerate(streams):
        with torch.cuda.device(r),torch.cuda.stream(s):
            bits=torch.arange(65536,dtype=torch.int32,device='cuda').to(torch.int16).view(torch.float16).reshape(256,256)
            lut=tables[r]=torch.empty_like(bits)
            torch.ops._C.silu_and_mul(lut,torch.cat((bits,torch.ones_like(bits)),dim=1))
            test=[]
            for k in (0x0000,0x8000,0x0001,0x8001,0x03ff,0x0400,0x3c00,0xbc00,0x3555,0x7bff,0xfbff,0x7c00,0xfc00,0x7e02,0xff55):
                y=torch.full_like(bits.view(torch.int16),k if k<32768 else k-65536).view(torch.float16)
                test.append(torch.cat((bits,y),dim=1))
                test.append(torch.cat((y,bits),dim=1))
            test.append(torch.cat((bits,bits.flip(dims=(0,))),dim=1))
            test.append(torch.cat((bits,bits.flip(dims=(1,))),dim=1))
            x=torch.cat(test,dim=0)
            target=torch.empty((x.shape[0],256),device='cuda',dtype=torch.float16)
            got=torch.empty_like(target)
            torch.ops._C.silu_and_mul(target,x)
            # Verify that vLLM chooses an equivalent path on the production [64,512] shape.
            alternate=torch.empty_like(target)
            for i in range(0,len(x),64):
                torch.ops._C.silu_and_mul(alternate[i:i+64],x[i:i+64])
            assert torch.equal(target.view(torch.int16),alternate.view(torch.int16))
            finite=x[:,:256].isfinite()&x[:,256:].isfinite()
            for method in (0,1,2):
                got.fill_(float('nan'))
                check(auditor(x.data_ptr(),got.data_ptr(),lut.data_ptr(),got.numel(),method,s.cuda_stream))
                bad=target.view(torch.int16)!=got.view(torch.int16)
                record=dict(gpu=r+3,method=method,total=got.numel(),finite=int(finite.count_nonzero()),
                            bitdiff=int(bad.count_nonzero()),finite_diff=int((finite&bad).count_nonzero()))
                rows.append(record)
                print('All half codes',record,flush=True)
    csvfile(out/'activation.csv',rows)
    passed=[method for method in (0,1,2) if all(z['bitdiff']==0 for z in rows if z['method']==method)]
    assert passed
    return passed
def prefix(d,z):
    data,off,backup=d
    p=[t.data_ptr() for t in data]
    return (z['plan'].data_ptr(),z['cnt'].data_ptr(),p[3],off,p[4],p[6],p[7],p[10],p[11],p[12])
def issue(args,s,v,trace):
    p,act,raw,lut=args
    if not v.fused:
        check(B.m13(*p,raw.data_ptr(),raw.data_ptr(),v.mix13,s))
        torch.ops._C.silu_and_mul(act,raw)
    else:
        check(united(*p,act.data_ptr(),raw.data_ptr() if trace else None,lut,v.fused,s))
def dispatch(d,z,stt,v,part,trace=False):
    assert part=='full'
    orig(d,z,stt,v,'join',trace)
    issue((prefix(d,z),z['act'],z['w13'],tables[z['act'].device.index].data_ptr()),stt,v,trace)
    orig(d,z,stt,v,'w2',trace)
    orig(d,z,stt,v,'sum',trace)
def screen(out,banks,passed):
    variants0=[ref]+[Combined(f'm{m}_l{l}_f{f}_'+('cap64' if key>1000 else 'free'),111,6,22128,key)
                     for key,m,l,f in variants() if m in passed]
    rows=[];timing=[]
    def run(x,y,stt,v,part,trace=False):
        for args in x:issue(args,stt,v,trace)
    for k,route,meta in cross.cases():
        if k not in SCREEN:continue
        c=B.Pair.__new__(B.Pair);c.k=k;c.streams=streams;c.data={};c.out={}
        keep=[]
        for r,s in enumerate(streams):
            with torch.cuda.device(r),torch.cuda.stream(s):
                x=cross.bundle(route,banks[r])
                y=[alloc() for i in range(len(x))]
                keep.extend((x,y))
                for d,z in zip(x,y):orig(d,z,s.cuda_stream,ref,'full',True)
                ref_a=torch.stack([z['act'] for z in y]);ref_g=torch.stack([z['w13'] for z in y])
                assert bool(torch.isfinite(ref_a).all()) and bool(torch.isfinite(ref_g).all())
                a=torch.empty_like(ref_a);g=torch.empty_like(ref_g)
                args=[(prefix(d,z),a[i],g[i],tables[r].data_ptr()) for i,(d,z) in enumerate(zip(x,y))]
                c.data[r]=args
                for v in variants0:
                    c.out[r,v.name]=None
                    a.fill_(float('nan'));g.fill_(float('nan'))
                    run(args,None,s.cuda_stream,v,'act',True)
                    bad_a=int((a.view(torch.int16)!=ref_a.view(torch.int16)).count_nonzero())
                    bad_g=int((g.view(torch.int16)!=ref_g.view(torch.int16)).count_nonzero())
                    a.fill_(float('nan'))
                    run(args,None,s.cuda_stream,v,'act',False)
                    without=int((a.view(torch.int16)!=ref_a.view(torch.int16)).count_nonzero())
                    rows.append(dict(**meta,gpu=r+3,variant=v.name,gate_diff=bad_g,act_diff=bad_a,noaudit_diff=without,
                                     bitdiff=bad_a+bad_g+without))
                    if rows[-1]['bitdiff']:print('Excluded',v.name,rows[-1],flush=True)
                s.synchronize()
        vs=[v for v in variants0 if not any(z['bitdiff'] for z in rows if z['variant']==v.name)]
        assert vs[0]==ref and len(vs)>1
        B.run=run
        try:timing.extend(c.test(vs,'act',11,1,1,43670,'screen'))
        finally:B.run=orig
        print('Screen',k,len(vs)-1,'variants',meta['unique'],'tasks OK',flush=True)
        csvfile(out/'screen-checks.csv',rows)
        csvfile(out/'screen-raw.csv',timing)
    items=summary([z for z in timing if any(z['variant']==v.name for v in vs)])
    csvfile(out/'screen-summary.csv',items)
    by=scores(items,'act','screen')
    def key(v):
        d=by[v.name]
        return d['median']+0.20*d['floor']
    selected=[]
    for family in (0,1,2):
        members=[v for v in vs[1:] if (v.fused%1000)//100-1==family]
        if members:
            chosen=max(members,key=key)
            print('Winner',chosen.name,by[chosen.name],flush=True)
            selected.append(chosen)
    for v in sorted(vs[1:],key=key,reverse=True)[:2]:
        if v not in selected:selected.append(v)
    return [ref]+selected
def main(out):
    setup()
    passed=exhaustive(out)
    banks=cross.snapshots(streams)
    vs=screen(out,banks,passed)
    print('Paired candidates',vs,flush=True)
    stats=cross.measure(streams,banks,vs,dispatch,B.verify,out,13)
    scoring={}
    for v in vs[1:]:
        data=[r for r in stats if r['variant']==v.name]
        assert len(data)==18
        hold=[r for r in data if r['k'] not in SCREEN]
        assert len(hold)==12
        scoring[v.name]=dict(median=st.median(r['saved_us'] for r in data),floor=min(r['saved_us'] for r in data),
            positive=sum(r['saved_us']>0 for r in data),wins=sum(r['wins'] for r in data),rounds=sum(r['rounds'] for r in data),
            holdout_median=st.median(r['saved_us'] for r in hold),holdout_wins=sum(r['wins'] for r in hold),
            holdout_positive=sum(r['saved_us']>0 for r in hold),code=v.fused)
    ok=[v for v,a in scoring.items() if a['median']>=8 and a['floor']>=-5 and a['wins']>=156
        and a['positive']>=15 and a['holdout_positive']>=10 and a['holdout_median']>=8 and a['holdout_wins']>=104]
    eligible=[v for v in ok if scoring[v]['code']%1000<200]
    chosen=max(ok,key=lambda key:scoring[key]['holdout_median'],default='unchanged')
    # Prefer the arithmetic-only implementation if it trails a table by less than 6 us / 38 calls.
    if eligible:
        direct=max(eligible,key=lambda key:scoring[key]['holdout_median'])
        if scoring[direct]['holdout_median']>=scoring[chosen]['holdout_median']-6:chosen=direct
    (out/'choice.json').write_text(json.dumps(dict(baseline=vars(ref),scores=scoring,selected=chosen),indent=2))
    print('Selected',chosen,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
