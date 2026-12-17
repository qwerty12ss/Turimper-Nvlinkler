"""Paired warm decode, excluding the first token. Never attribute all jitter to training."""
from summary import *
def split(a,b):
    shown=[]
    assert len(a)==len(b) and a
    for ctrl,item in zip(a,b):
        for k in ('k','task','generated','cached','image'):
            assert ctrl[k]==item[k]
        wa,wb=int(float(ctrl['windows'])),int(float(item['windows']))
        da,db=float(ctrl['decode_s']),float(item['decode_s'])
        n=int(ctrl['generated'])-1
        windows=(wa-wb)*da/wa
        change=wb*(da/wa-db/wb)
        assert abs(windows+change-(da-db))<1e-6
        shown.append(dict(control=ctrl['engine'],engine=item['engine'],k=item['k'],task=item['task'],n=n,
            base_s=da,decode_s=db,windows=wb,saved=wa-wb,saved_by_count_ms=windows*1000,saved_by_cost_ms=change*1000,
            gain=100*(da/db-1),total_gain_ms=1000*(float(ctrl['wall_s'])-float(item['wall_s'])),
            settled_gain_ms=1000*(float(ctrl['wall_s'])-float(item['wall_s']))+float(ctrl['drain_ms'])-float(item['drain_ms'])))
    return shown
def report(rows):
    def total(k):return sum(r[k] for r in rows)
    da,db=total('base_s'),total('decode_s')
    leave=[100*((da-r['base_s'])/(db-r['decode_s'])-1) for r in rows]
    return dict(control=rows[0]['control'],engine=rows[0]['engine'],gain=100*(da/db-1),
        wins=sum(r['gain']>0 for r in rows),count_wins=sum(r['saved']>0 for r in rows),
        wins20=sum(r['gain']>=20 for r in rows),min_loo=min(leave),max_loo=max(leave),
        saved=total('saved'),saved_by_count_ms=total('saved_by_count_ms'),saved_by_cost_ms=total('saved_by_cost_ms'),
        total_gain_ms=total('total_gain_ms'),settled_gain_ms=total('settled_gain_ms'))
def analyze():
    assert (D/'finished-six').exists()
    data=list(csv.DictReader(open(D/'data/six.csv')))
    assert len(data)==48
    def select(arm):
        a=[r for r in data if r['engine']==arm and r['phase']=='warm']
        assert len(a)==len({(r['k'],r['task']) for r in a})==6
        return sorted(a,key=lambda r:(r['k'],r['task']))
    comparisons=[];paired=[]
    for base,test in [('H15','H19'),('H15','H22P'),('H15','H22'),('H19','H22P'),('H19','H22'),('H22P','H22')]:
        p=split(select(base),select(test));paired+=p
        r=report(p);comparisons.append(r)
        print(*[round(k,4) if type(k)==float else k for k in r.values()])
    write('pairs.csv',paired);write('pairs-total.csv',comparisons)
    for arm in ['H15','H19','H22P','H22']:
        def stat(f):return sum(float(r[f])for r in select(arm))
        if arm=='H15':budget=stat('decode_s')/1.2
        print(arm,'budget',round(budget,4),'need ms/window',round(1000*budget/stat('windows'),5),
              'less windows %',round(100*(1-budget/stat('decode_s')),5))
if __name__=='__main__':analyze()
