"""Numerical checks using anonymous measurements only."""
from pathlib import Path
import math,csv
D=Path(__file__).parent/'data'
def read(name):
    with (D/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def check(name,n,t):
    rows=read(name)
    assert len(rows)==n and sum(int(x['positions']) for x in rows)==t
    for r in rows:
        assert r['n']==r['m']==r['common']==r['positions']==r['same_bits']
        assert not any(float(r[k]) for k in ('changed_ids','changed_logits','bad_argmax','max','mean','max_abs'))
    print(name,len(rows),t,'exact')
def run():
    check('short-kl',15,930)
    check('agent-kl',47,18582)
    check('six-kl',6,47229)
    controls=read('agents')
    assert len(controls)==7
    samples=read('switches')
    assert len(samples)==235
    for c in controls:
        x={k:float(v) for k,v in c.items() if k!='arm'}
        assert x['req']==47 and x['generated']==18582 and x['cached']==41472
        assert math.isclose(x['rate'],(x['generated']-47)/x['decode'])
        assert math.isclose(x['pct'],100*x['accepted']/x['drafted'])
        assert math.isclose(x['ms'],1000*x['decode']/x['windows'])
        if c['arm'].count('_')==2:
            n=c['arm'].split('_')[1]
            calls=[p for p in samples if p['experts']==n]
            assert len(calls)==47
            for key,metric in [('windows','windows'),('decode_s','decode'),('saved','saving'),('wall_s','wall')]:
                assert math.isclose(sum(float(p[key]) for p in calls),x[metric])
    assert max(controls[2:],key=lambda c:float(c['rate']))['arm']=='WSP_8_11'
    q=[p for p in samples if p['experts']=='8']
    assert [sum(int(p[key]) for p in q) for key in ('switches','replacements')]==[649,2]
    mixed=read('mixed')
    assert sum(int(x['tokens']) for x in mixed)==8023
    assert sum(float(x['old'])-float(x['new']) for x in mixed)==-5
    assert len(read('short'))==48
    for row in read('short'):
        assert int(row['image_tokens'])==1024
    from final import calculate
    calculate()
if __name__=='__main__':run()
