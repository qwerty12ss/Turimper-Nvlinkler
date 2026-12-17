"""Recompute the primary results directly from exported rows. No external packages or GPU."""
import csv, math, sys
from pathlib import Path
from statistics import mean
from collections import Counter

root=Path(__file__).resolve().parents[1]
def rows(relative):
    with (root/relative).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-10),(x,y)

def compare(table,k,v,metric,a,b):
    [entry]=[r for r in table if (r['session'],r['k'],r['version'],r['metric'])==('A',str(k),v,metric)]
    for key,value in [('split',a),('local',b),('delta',b-a),('pct',100*(b-a)/a)]:
        close(entry[key],value)

def kl(pairs,n):
    for row in pairs:
        assert all(int(row[prop])==n for prop in ['positions','n','m','common','same_bits'])
        assert all(float(row[prop])==0 for prop in ['bad_argmax','changed_ids','changed_logits','max_abs','mean','p95','max'])
    return len(pairs)*n

def fixed(table,fields):
    for f in fields.split():
        assert len({r[f] for r in table})==1,f

def cached(k):
    return int(k)*1024//2304*2304

def val(table,m):
    return mean(float(r[m]) for r in table)

def main():
    if not __debug__: raise RuntimeError('Run without -O')
    short=rows('summary/short.csv')
    all_pairs=rows('data/six-kl.csv')
    six=rows('data/six.csv')
    total=rows('summary/aggregate.csv')
    spans=rows('data/spans.csv')
    tests=rows('data/quality.csv')
    arms={'H19':('Ss','Bb'),'H15':('V','U')}
    compared=0
    assert len(spans)==4*2*4
    for k in (64,128,256,512):
        data=rows('data/shorta%d.csv'%k)
        assert len(data)==116
        fixed(data,'id_hash text_hash generated windows accepted drafted')
        assert all(r['answer_ok']=='True' and int(r['prompt'])==1024*k and int(r['image_tokens'])==1024 for r in data)
        assert Counter(r['graph'] for r in data if int(r['cached'])==0)==Counter('BS')
        clean=[r for r in data if r['tag'].startswith(('speed','control','h15'))]
        assert Counter(r['graph'] for r in clean)==Counter('BbSsUV'*16)
        assert all(int(r['cached'])==cached(k) for r in clean)
        for version,(left,right) in arms.items():
            for m in 'window_ms wall_s decode_s decode_tps visible_s ttft_s prefill_s accepted_pct'.split():
                a,b=(val([r for r in clean if r['graph'] in z],m) for z in (left,right))
                compare(short,k,version,m,a,b)
        pairs=rows('data/kla%d.csv'%k)
        assert len(pairs)==8
        compared+=kl(pairs,int(data[0]['generated']))
        ss=[r for r in spans if int(r['k'])==k]
        assert sorted((r['gpu'],r['graph']) for r in ss)==[(g,x) for g in '34' for x in 'BSbs']
        for r in ss:
            joins=10 if r['graph'] in 'Ss' else 0
            assert float(r['joins'])==joins and float(r['all_barriers'])==joins+2
    assert len(six)==66 and len(all_pairs)==24 and len(tests)==36
    n_total=0
    for k in (256,512):
        for task in ('guide','print','scene'):
            batch=[r for r in six if (int(r['k']),r['task'])==(k,task)]
            assert len(batch)==11
            for phase,graphs in [('cold','S'),('warm','BbSsUV'),('audit','BSUV')]:
                assert Counter(r['graph'] for r in batch if r['phase']==phase)==Counter(graphs)
            assert all(int(r['prompt'])==1024*k and int(r['image'])==1024 and r['finish']=='stop' for r in batch)
            assert all(r['same_ids']==r['same_text']==r['same_h14_ids']=='True' for r in batch)
            assert all(int(r['cached'])==cached(k) and int(r['hit'])>0 for r in batch if r['phase']=='warm')
            fixed(batch,'request_sha256 image_sha256 input_sha256 answer_sha256 ids_sha256 generated windows accepted proposed')
            n=int(batch[0]['generated'])
            n_total+=n
            tail='-%d-%s-audit'%(k,task)
            pairs=[r for r in all_pairs if r['ref'].endswith(tail) and r['variant'].endswith(tail)]
            assert sorted(r['ref'][0]+r['variant'][0] for r in pairs)==['SB','VB','VS','VU']
            compared+=kl(pairs,n)
            quality=[r for r in tests if int(r['k'])==k and r['task']==task]
            assert Counter(r['graph'] for r in quality)==Counter('BbSsUV')
            fixed(quality,'passed total failed')
    assert n_total==47229 and compared==190964
    for graph in 'BbSsUV':
        assert sum(int(r['passed']) for r in tests if r['graph']==graph)==91
        assert sum(int(r['total']) for r in tests if r['graph']==graph)==96
    for version,(left,right) in arms.items():
        for k in ('256','512','all'):
            def arm(graphs):
                subset=[r for r in six if r['phase']=='warm' and r['graph'] in graphs and (r['k']==k or k=='all')]
                n=6 if k=='all' else 3
                assert len(subset)==n*len(graphs)
                t={m:math.fsum(float(r[m]) for r in subset)/len(graphs)
                   for m in 'wall_s decode_s ttft_s visible_stream prefill_s accepted proposed windows generated'.split()}
                t['decode_tps']=(t['generated']-n)/t['decode_s']
                t['accepted_pct']=100*t['accepted']/t['proposed']
                t['window_ms']=1000*t['decode_s']/t['windows']
                return t
            a,b=arm(left),arm(right)
            for m in 'wall_s decode_s window_ms decode_tps ttft_s visible_stream prefill_s accepted_pct'.split():
                compare(total,k,version,m,a[m],b[m])
            if k=='all':
                print('%s %.6f -> %.6f s, %+.4f%%'%(version,a['wall_s'],b['wall_s'],100*(b['wall_s']/a['wall_s']-1)))
    print('OK: 384 timed short requests, 66 full requests incl. 36 timed, %d tokens, %d position comparisons'%(n_total,compared))
    print('Checks published comparison records and hashes. Original logits are not included.')
if __name__=='__main__':main()
