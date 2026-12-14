"""Recompute both expert maps and the main D comparisons without CUDA."""
from pathlib import Path
import csv, json, statistics, math
from collections import defaultdict
from build import validate, HERE

def rows(name):
    with (HERE/'results'/name).open() as f:
        return list(csv.DictReader(f))

def near(x,y):
    if not math.isclose(float(x),float(y),rel_tol=1e-8,abs_tol=1e-11):
        raise AssertionError((x,y))

def selection():
    entries=rows('expert_evidence.csv')
    assert len(entries)==10240
    table=defaultdict(list)
    for row in entries:
        table[int(row['layer'])].append(row)
    for pct,path in [(15,'results/mask15.json'),(30,'mask30.json')]:
        derived=[];held=total=0.
        for layer in range(40):
            group=table[layer]
            assert sorted(int(x['expert']) for x in group)==list(range(256))
            norm=sum(float(r['train_ref'])*float(r['train_w2']) for r in group)
            small=[]
            for row in group:
                f=lambda k:float(row[k])
                score=f('train_diff')*f('train_w2')/norm
                near(score,f('train_score'))
                if 0<layer<39 and f('train_n')>=48 and f('held_n')>=16 and f('train_diff')<=.16*f('train_ref'):
                    small.append((score,int(row['expert'])))
                total+=f('held_score')
                held+=f('held_score')*int(row[f'p{pct}'])
            n,remainder=divmod(10240*pct//100,38)
            ids=sorted(e for _,e in sorted(small)[:n+int(layer<=remainder)])
            assert ids==sorted(int(r['expert']) for r in group if int(r[f'p{pct}']))
            derived.append(ids)
        assert derived==json.loads((HERE/path).read_text())
        print(pct, sum(map(len,derived)), 'held error mass (%)',round(100*held/total,3))

def quality():
    rows_by_pair=defaultdict(list)
    for x in rows('divergence.csv'):
        rows_by_pair[x['pair'],x['k']].append(x)
    for item in rows('numeric.csv'):
        x=rows_by_pair[item['pair'],item['k']]
        assert len(x)==int(item['n'])
        assert sum(int(t['same_top1']) for t in x)==int(item['same_count'])
        near(statistics.mean(float(t['kl']) for t in x), item['full'])
    for pair in ('r_v','v_c','v_d','v_e','c_d','c_e','d_e'):
        x=sum([rows_by_pair[pair,str(k)] for k in (128,256,512)],[])
        vis=[t for t in x if int(t['visible'])]
        assert len(x)==3486 and len(vis)==1241
        kl=statistics.mean(float(t['kl']) for t in x)
        same=sum(int(t['same_top1']) for t in vis)
        if pair!='r_v':
            result=next(t for t in rows('pairs.csv') if t['pair']==pair and t['k']=='all')
            near(kl,result['kl']);near(same/len(vis),result['visible_top1'])
        print(pair,round(kl,7),same,'/',len(vis))

def speed():
    source=rows('comparison.csv')
    assert len(source)==18 and len(rows('times.csv'))==60
    for result in rows('summary.csv'):
        runs=[r for r in source if r['lab'][0]==result['lab'][0] and r['k']==result['k']]
        assert len(runs)==int(result['free_runs'])
        for key in ('pp','dec','ms','accept_pct'):
            near(statistics.median(float(r[key]) for r in runs),result[key])
        for r in runs:
            near(100*int(r['accepted'])/int(r['offered']),r['accept_pct'])
            near((int(r['gen'])-1)*1000/int(r['steps'])/float(r['ms']),r['dec'])
    print('18 generations, 12 summaries OK')

if __name__=='__main__':
    validate()
    selection()
    quality()
    speed()
