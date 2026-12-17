"""Recompute the four H10/R6 comparisons from paired case-level counters."""
import csv, math
from pathlib import Path
src = Path(__file__).parent / 'results'
def load(name):
    with (src/name).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))

if __name__ == '__main__':
    data=load('matched-cases.csv')
    summary=load('matched-stats.csv')
    for group,n in [('all68',68), ('H',8)]:
        base=None
        for model in ['H10','R6-base','R6-p38','R6']:
            rows=[r for r in data if r['model']==model and (group=='all68' or r['group']==group)]
            prompts={(r['case'],r['input'],r['tokens']) for r in rows}
            if base is None:
                base=prompts
            assert len(prompts)==len(rows)==n and base==prompts
            assert all(x['id_hash_equal']==x['text_hash_equal']=='True' and int(x['cached'])==129024 for x in rows)
            t=sum(float(x['window'])*float(x['windows']) for x in rows)
            def total(column):
                return sum(float(x[column]) for x in rows)
            assert total('offered')==7*total('windows')
            actual={'tps':1000*(total('tokens')-n)/t,'window':t/total('windows'),
                    'accept':100*total('accepted')/total('offered'),'pp':total('pp')/n}
            expected,=[r for r in summary if r['group']==group and r['model']==model]
            for k,v in actual.items():
                assert math.isclose(v,float(expected[k]),rel_tol=1e-10),(group,model,k)
            print(group,model,*(round(v,5) for v in actual.values()))
