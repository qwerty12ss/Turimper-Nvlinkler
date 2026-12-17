"""N32 and N16. Screen on 3 real route windows, confirm paired complete section on all 9."""
import sys
import bench as B
import cross
from bench import *
from gen_narrow import variants

SCREEN=(12820,25650,51280)

def load_libs():
    global stream_set,ctrl
    stream_set=B.init('mem')
    orig13,orig2=B.m13,B.m2
    arg=[P]*3+[I]+[P]*8+[I,P]
    m=ct.CDLL(str(BASE/'narrow.so'))
    n13,n2=(op(m,a,arg) for a in ('w13x','w2x'))
    rate=op(ct.CDLL(str(BASE/'rate.so')),'w13rate',arg)
    def w13(*args):
        return (n13 if args[-2]>=20000 else rate if args[-2]>=100 else orig13)(*args)
    def w2(*args):
        return (n2 if args[-2]>=20000 else orig2)(*args)
    B.m13,B.m2=w13,w2
    a=json.loads((BASE/'rate-results/choice.json').read_text())
    w=a['scores'][a['selected']]['code'] if a['selected']!='unchanged' else 3
    ctrl=Variant('H11K',w,6,22128)
    print('Reference',ctrl,flush=True)
def variant(gate,key):
    return Variant(('W13_' if gate else 'W2_')+str(key),key if gate else ctrl.mix13,ctrl.mix2 if gate else key,ctrl.sumchoice)
def screen(which,banks,output):
    checks=[];timing=[]
    base=B.run
    gate=which=='w13'
    vs=[ctrl]+[variant(gate,k[0]) for k in variants(gate)]
    def launch(x,y,stt,v,part,trace=False):
        for args in x:
            k=v.mix13 if gate else v.mix2
            check((B.m13 if gate else B.m2)(*args,k,stt))
    for k,route,meta in cross.cases():
        if k not in SCREEN:continue
        c=B.Pair.__new__(B.Pair);c.k=k;c.streams=stream_set;c.data={};c.out={}
        keep=[]
        for r,s in enumerate(stream_set):
            with torch.cuda.device(r),torch.cuda.stream(s):
                x=cross.bundle(route,banks[r])
                y=[alloc() for i in range(len(x))]
                keep.extend((x,y))
                for d,z in zip(x,y):base(d,z,s.cuda_stream,ctrl,'full',True)
                ref=torch.stack([z[which] for z in y])
                assert bool(torch.isfinite(ref).all())
                temp=torch.empty_like(ref)
                keep.extend((ref,temp))
                args=[]
                for idx,((d,off,backup),z) in enumerate(zip(x,y)):
                    h=[a.data_ptr() for a in d];target=temp[idx].data_ptr()
                    head=(z['plan'].data_ptr(),z['cnt'].data_ptr(),h[3],off)
                    if gate:info=(h[4],h[6],h[7],h[10],h[11],h[12],target,target)
                    else:info=(z['act'].data_ptr(),h[8],h[9],h[13],h[14],h[15],h[1],target)
                    args.append(head+info)
                c.data[r]=args
                for v in vs:
                    c.out[r,v.name]=None
                    temp.fill_(float('nan'))
                    launch(args,None,s.cuda_stream,v,which)
                    bad=int(torch.count_nonzero(ref.view(torch.int16)!=temp.view(torch.int16)))
                    checks.append(dict(**meta,gpu=r+3,variant=v.name,bitdiff=bad))
                    if bad:
                        csvfile(output/(which+'-checks.csv'),checks)
                        raise RuntimeError(('narrow bitdiff',which,r,k,v.name,bad))
                s.synchronize()
        B.run=launch
        try:timing.extend(c.test(vs,which,9,1,1,23031,'screen'))
        finally:B.run=base
        print(which,k,len(vs)-1,'variants',meta['unique'],'tasks OK',flush=True)
        csvfile(output/(which+'-checks.csv'),checks)
        csvfile(output/(which+'-raw.csv'),timing)
    items=summary(timing);csvfile(output/(which+'-summary.csv'),items)
    by=scores(items,which,'screen')
    def key(v):
        d=by[v.name]
        return d['median']+0.20*d['floor']
    selected=[]
    for f in (2,4):
        chosen=max((v for v in vs[1:] if int(v.name.split('_')[1])//10000==f),key=key)
        print('Screen',chosen.name,by[chosen.name],flush=True)
        selected.append(chosen)
    return sorted(selected,key=key,reverse=True),by
def main(output):
    load_libs()
    banks=cross.snapshots(stream_set)
    left,a=screen('w13',banks,output)
    right,b=screen('w2',banks,output)
    vs=[ctrl,left[0],right[0],Variant('combo',left[0].mix13,right[0].mix2,ctrl.sumchoice)]
    for v,z in ((left[1],a),(right[1],b)):
        if z[v.name]['median']>=-10:vs.append(v)
    print('Paired candidates',vs,flush=True)
    stats=cross.measure(stream_set,banks,vs,B.run,B.verify,output,13)
    scoring={}
    for v in vs[1:]:
        data=[r for r in stats if r['variant']==v.name]
        assert len(data)==18
        hold=[r for r in data if r['k'] not in SCREEN]
        assert len(hold)==12
        scoring[v.name]=dict(median=st.median(r['saved_us'] for r in data),floor=min(r['saved_us'] for r in data),
            positive=sum(r['saved_us']>0 for r in data),wins=sum(r['wins'] for r in data),rounds=sum(r['rounds'] for r in data),
            holdout_median=st.median(r['saved_us'] for r in hold),holdout_wins=sum(r['wins'] for r in hold),
            holdout_positive=sum(r['saved_us']>0 for r in hold),codes=(v.mix13,v.mix2))
    ok=[v for v,a in scoring.items() if a['median']>=8 and a['floor']>=-5 and a['wins']>=156
        and a['positive']>=15 and a['holdout_positive']>=10 and a['holdout_median']>=8 and a['holdout_wins']>=104]
    chosen=max(ok,key=lambda key:scoring[key]['holdout_median'],default='unchanged')
    (output/'choice.json').write_text(json.dumps(dict(baseline=vars(ctrl),scores=scoring,selected=chosen),indent=2))
    print('Selected',chosen,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
