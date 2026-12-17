"""Sensitivity calculation with both paths improved by the same fraction.
No reuse of timings from other hardware. All inputs are A, H19, in us per window.
"""
from aggregate import A,load,save,avg
import math
def main():
    spans=load(A/'data/spans.csv')
    rows=[]
    for k in ('64','128','256','512'):
        for gpu in ('both','3','4'):
            for pair in ('SsBb','SB','sb'):
                sel=[x for x in spans if x['k']==k and x['graph'] in pair and (gpu=='both' or x['gpu']==gpu)]
                local=[x for x in sel if x['graph'] in 'Bb']
                split=[x for x in sel if x['graph'] in 'Ss']
                assert len(local)==len(split)>0
                def diff(m):return avg(local,m)-avg(split,m)
                score,select,span=map(diff,['score','select','span'])
                credit=-sum(diff(m) for m in ['barrier','join','other'])
                assert min(credit,score,select)>0 and math.isclose(score+select-credit,span,abs_tol=1e-7)
                r=dict(k=k,gpu=gpu,captures=pair,extra_score_us=score,extra_select_us=select,
                       saving_other_us=credit,observed_span_delta_us=span,
                       if_select_free_delta_us=score-credit,if_score_free_delta_us=select-credit,
                       pct_equal_cut_score_select=100*span/(score+select),
                       pct_equal_cut_select_only=100*span/select,pct_equal_cut_score_only=100*span/score)
                rows.append(r)
        z=[r for r in rows if r['k']==k]
        x=z[0]
        individual=[r['if_select_free_delta_us'] for r in z if r['gpu']!='both' and len(r['captures'])==2]
        print(k,*[round(x[c],3) for c in list(x)[3:]],round(min(individual),3),round(max(individual),3))
    save('symmetric',rows)
if __name__=='__main__':main()
