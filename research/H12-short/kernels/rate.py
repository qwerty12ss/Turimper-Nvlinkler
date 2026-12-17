"""Short W13 split-K tail and activation probes. Direct baseline = H12 cache + mask."""
from bench import *
import bench as B
import sys
import cross
def main():
    out=Path(sys.argv[1])
    streams=B.init('mem')
    lib=ct.CDLL(str(BASE/'rate.so'))
    rate=B.op(lib,'w13rate',[P]*3+[I]+[P]*8+[I,P])
    cached=B.m13
    def dispatch(*args):
        return (cached if args[-2]<100 else rate)(*args)
    B.m13=dispatch
    ref=Variant('H11K',3,6,22128)
    vs=[ref]
    for act in (0,1,2):
        for split in range(7):
            codes=[100+act*10+split]
            if split in (1,3,6):codes.append(200+act*10+split)
            for code in codes:
                name=('cap64' if code>=200 else 'free')+'_'+('all','share','zero')[act]+f'_s{split}'
                vs.append(Variant(name,code,6,22128))
    print('Control = sum12 22128, W13 3, W2 6',flush=True)
    checks=[];timing=[];pairs=[Pair(key,streams,vs,checks) for key in ORDER]
    csvfile(out/'layout-checks.csv',checks)
    for pair in pairs:
        timing.extend(pair.test(vs,'w13',9,8,6,1791,'screen'))
        timing.extend(pair.test(vs,'full',9,8,6,1792,'screen'))
        csvfile(out/'screen-raw.csv',timing)
        print('Screened',pair.k,flush=True)
    summary0=summary(timing);csvfile(out/'screen.csv',summary0)
    full=scores(summary0,'full','screen');single=scores(summary0,'w13','screen')
    score=lambda v:full[v.name]['median']+.20*full[v.name]['floor']+.25*single[v.name]['median']
    choices=sorted((v for v in vs[1:] if v.mix13!=100),key=score,reverse=True)
    short=[ref]+choices[:2]
    for group in (lambda v:v.mix13>=200,lambda v:v.mix13%100<10):
        add=next(v for v in choices if group(v))
        if add not in short:short.append(add)
    print('Selected for rotating replay',short,flush=True)
    direct=cross.measure(streams,cross.snapshots(streams),short,B.run,B.verify,out,13)
    sc={}
    for v in short[1:]:
        data=[r for r in direct if r['variant']==v.name]
        assert len(data)==18
        sc[v.name]=dict(median=st.median(r['saved_us'] for r in data),floor=min(r['saved_us'] for r in data),
            positive=sum(r['saved_us']>0 for r in data),wins=sum(r['wins'] for r in data),rounds=sum(r['rounds'] for r in data),code=v.mix13)
    ok=[v for v,a in sc.items() if a['median']>=6 and a['positive']>=15 and a['floor']>=-5 and a['wins']>=156]
    chosen=max(ok,key=lambda key:sc[key]['median'],default='unchanged')
    (out/'choice.json').write_text(json.dumps(dict(baseline=vars(ref),scores=sc,selected=chosen),indent=2))
    print('Result',chosen,flush=True)
if __name__=='__main__':main()
