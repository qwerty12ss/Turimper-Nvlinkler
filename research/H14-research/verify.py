"""Reconcile anonymized timing tables and paired CUDA-event data without PyTorch."""
import csv, json, statistics as stats, sys
from pathlib import Path
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src/'kernels'))
from summarize import paired

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def med(rs,c):
    return stats.median(float(x[c]) for x in rs)

def main():
    if not __debug__:raise SystemExit('Run without -O')
    t=rows(src/'tokenizer.csv')
    assert len(t)==60 and all(x['exact']=='True' for x in t)
    for k in ('128','256','512'):
        r=[x for x in t if x['k']==k and 1<=int(x['trial'])<=11]
        assert len(r)==11 and all(int(x['hit']) and int(x['reused'])>0 for x in r)
        for x in t:
            if x['scope_reset']=='True':assert int(x['hit'])==0
        print('encoder',k,med(r,'base_ms'),med(r,'new_ms'))
    l=rows(src/'layout.csv')
    assert len(l)==14 and sum(int(x['trials']) for x in l)==168
    assert all(x['ok']=='True' and int(x['h2d_rows'])==256 and int(x['max_backup_rows'])==28 for x in l)
    tr=rows(src/'traffic.csv')
    assert len(tr)==180
    for test in dict.fromkeys(x['test'] for x in tr):
        t=[x for x in tr if x['test']==test]
        assert sorted(int(x['round']) for x in t)==list(range(15))
        assert all(float(x['slow_ms'])==max(float(x['rank0']),float(x['rank1'])) for x in t)
        print(test,med(t,'slow_ms'))
    p=src/'kernels/results-20261216-110237-879661'
    assert (p/'COMPLETE').is_file()
    g=rows(p/'w13.csv')
    expected=[v for k in (128,256,512) for v in paired(p,f'w13-{k}-',150)]
    assert len(g)==len(expected)==2250
    for x,y in zip(g,expected):
        assert x=={k:str(v) for k,v in y.items()}
    for summary in rows(p/'w13-groups.csv'):
        sub=[x for x in g if all(x[c]==summary[c] for c in ('op','variant','source'))]
        assert len(sub)==int(summary['cases'])
        assert sum(float(x['paired_us_saved'])>0 for x in sub)==int(summary['wins'])
        assert med(sub,'paired_us_saved')==float(summary['median_us_saved'])
    real=[x for x in g if x['source']=='capture' and x['op']=='pair' and x['variant']=='pair16']
    assert [float(x['paired_us_saved']) for x in real]==[.68,.818,.084]
    assert [int(x['wins']) for x in real]==[30,27,20]
    ncu=src/'ncu/results-20261216-111708'
    ns=rows(ncu/'ncu.csv')
    assert len(ns)==24 and (ncu/'COMPLETE').is_file()
    for kernel in ('R6-W13','pair16-W13','R6-W2','addr-W2'):
        t=[x for x in ns if x['kernel']==kernel]
        assert sorted((int(x['gpu']),int(x['k'])) for x in t)==[(gpu,k) for gpu in (3,4) for k in (128,256,512)]
        print(kernel, {key: med(t,key) for key in ('inst','dram','tensor','long_score','eligible','lg')})
    print('H14 PASS')
if __name__=='__main__':main()
