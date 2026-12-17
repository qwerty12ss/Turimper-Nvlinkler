"""Final reconciliation. Run beside kl.py and tables.py in the private lab."""
from pathlib import Path
import json,csv,statistics as st,math,sys,hashlib
import tables as a
from kl import compare
H=a.H
folder=H/'tables'
def save(file,vals):a.save(folder/file,vals)
def eq(left,right):
    return left['id_hash']==right['id_hash'] and left['text_hash']==right['text_hash']
def audit(r):
    assert r['phase']=='audit'
    return r['tag']
def select(src,k,j,mode,phase):
    items=[r for r in src if (r['case'],r['mode'],r['phase'])==(j,mode,phase)]
    assert items and all(r['k']==k for r in items)
    return items
def summary(ks,full):
    allkl=[];cases=[];res=[];scores=[]
    for k in ks:
        src=a.read('time'+str(k))
        log=a.read('ladder') if k==128 else src
        reps=3 if k==128 else 1
        modes=list(range(5))
        ref=select(log,k,'fox',0,'audit')[0]
        for mode in modes:
            test=select(log,k,'fox',mode,'audit')[0]
            assert ref['cached']==test['cached'] and ref['prompt']==test['prompt']
            d=dict(k=k,mode=mode,**compare(audit(ref),audit(test)))
            print('KL',k,mode,d['common'],d['positions'],d['same_bits'],d['mean'],d['bad_argmax'],flush=True)
            assert eq(test,ref) and d['n']==d['positions']==d['same_bits'] and not d['bad_argmax']
            if mode:
                check=select(log,k,'fox',mode,'verify')[0]
                assert check['verifies']==4 and check['reuse']==2
                allkl.append(d)
        timed=[a.row(x) for x in src if x['phase']=='time']
        assert len(timed)==reps*15
        for j in ('fox','fields','text'):
            base=select(timed,k,j,0,'time')
            for m in modes:
                arm=select(timed,k,j,m,'time')
                assert len(base)==len(arm)==reps
                for r in arm:
                    assert r['reuse']==2*(m!=0)
                    assert r['cached']==base[0]['cached']>0 and r['uncached']==base[0]['uncached']
                    assert eq(r,base[0]),r['tag']
                    assert r['verified138'] and r['arm_L'] and not r['mismatch'] and r['accepted']==base[0]['accepted']
                    if m==4:assert r['keep']
                s=a.aggregate(arm);b=a.aggregate(base)
                cases.append(dict(k=k,task=j,mode=m,n=reps,match=True,out=arm[0]['generated'],hit=arm[0]['cached'],suffix=arm[0]['uncached'],ttft_saved_ms=round(b['ttft']-s['ttft'],2),**s))
        for mode in modes:
            arm=[x for x in timed if x['mode']==mode]
            s=a.aggregate(arm)
            res.append(dict(k=k,mode=mode,n=len(arm),**s))
        if not full: continue
        final=a.read('final'+str(k))
        warm=select(final,k,'fox',4,'audit')[0]
        ctl=select(final,k,'fox',0,'audit')[0]
        checks=select(final,k,'fox',4,'verify')[0]
        assert checks['verifies']==4 and checks['reuse']==2 and checks['gpu0']['fast_plan'] and checks['gpu0']['keep']
        for before in [ctl,ref]:
            d=dict(k=k,mode='final',**compare(audit(before),audit(warm)))
            allkl.append(d)
            print('Final KL',k,d['ref'],d['n'],d['m'],d['positions'],d['same_bits'],d['mean'])
        control_cold=a.read('chain128') if k==128 else src
        for phase in ['cold','clean']:
            for m in (0,4):
                data=[a.row(x) for x in (control_cold if (phase,m)==('cold',0) else final) if x['phase']==phase and x['mode']==m]
                assert data
                refset=control_cold if phase=='cold' else final
                matches=[eq(x,select(refset,k,x['case'],0,phase)[0]) for x in data]
                scores.append(dict(k=k,phase=phase,mode=m,n=len(data),matches=sum(matches),**a.aggregate(data)))
    save('accuracy.csv',allkl)
    save('tasks.csv',cases)
    save('stages.csv',res)
    if full:save('final.csv',scores)
if __name__=='__main__':summary(list(map(int,sys.argv[1:])) or [128,256,512],not sys.argv[1:])
