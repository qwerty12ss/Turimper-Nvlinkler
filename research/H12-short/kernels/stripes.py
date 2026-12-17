"""Short W13 coalescing screen on the same dynamic LRU graph as PRMT."""
from pathlib import Path
import ctypes as ct
import sys,time,json
import replay5 as Q
import stage5_install as S
from gen_stripes import variants

def candidates(control):
    g=41610 if control.merged==110002 else control.grouped
    delta=50000 if Q.packed(control.merged) else 0
    return [control]+[Q.Step(f'stripe{l}_shared{s}_cache{m}_c{c}_u{u}',merged=k+delta,grouped=g)
            for k,l,s,m,c,u in variants()]

def shortlist(screen,vs):
    ordered=sorted(vs[1:],key=lambda v:Q.rank_name(screen,v),reverse=True)
    picked=[vs[0]]+ordered[:2]
    for select in (lambda v:'_shared0_' in v.name,lambda v:'_shared1_' in v.name,lambda v:'_c0_' in v.name):
        if not any(select(v) for v in picked[1:]):picked.append(next(v for v in ordered if select(v)))
    return picked

def main(out):
    start=time.monotonic()
    Q.setup(out)
    r5=Q.baseline
    prev=json.loads((Q.BASE/'words-results/choice.json').read_text())
    assert prev['r5']==Q.W.config()
    if prev['selected']!='unchanged':
        selected=S.accepted()
        Q.baseline=Q.Step(merged=selected['merged'],grouped=selected['grouped'])
    origin=Q.baseline
    print('Reference',origin,'R5',r5,flush=True)
    lib=ct.CDLL(str(Q.BASE/('stripes_p.so' if Q.packed(origin.merged) else 'stripes.so')))
    Q.dispatch13['stripes']=Q.choice13(lib,'stripe13_call')
    vs=candidates(origin)
    assert len(vs)==57 and len({v.merged for v in vs})==57
    cases=list(Q.windows())
    assert len(cases)==12
    Q.csvfile(out/'cases.csv',[x[0] for x in cases])
    Q.C.edges(vs,out,Q.static_case)
    ranks=[]
    for r,s in enumerate(Q.C.streams):
        with Q.torch.cuda.device(r),Q.torch.cuda.stream(s):ranks.append(Q.Rank(r,s))
    screen=Q.execute(ranks,[x for x in cases if x[0]['phase']=='screen'],vs,out,'screen',9,start)
    final=shortlist(screen,vs)
    print('stripe finalists',final,flush=True)
    paired=Q.execute(ranks,cases,final,out,'verify',13,start)
    scores={v.name:Q.aggregate(paired,v) for v in final[1:]}
    for name,q in scores.items():
        print(name,'median, min',round(q['overall']['median'],3),round(q['overall']['floor'],3),
              'hold med',round(q['holdout']['median'],3),'wins',q['holdout']['wins'],'/',q['holdout']['rounds'],
              'hit/miss',round(q['hit']['median'],3),round(q['miss']['median'],3),flush=True)
    winners=[name for name,q in scores.items() if Q.eligible(q)]
    pick=max(winners,key=lambda n:scores[n]['holdout']['median'],default='unchanged')
    direct=None
    if r5!=origin and pick!='unchanged':
        Q.baseline=r5
        winner=next(v for v in final if v.name==pick)
        compare=out/'direct';compare.mkdir()
        side=Q.execute(ranks,cases,[r5,winner],compare,'verify',13,start)
        direct=Q.aggregate(side,winner)
        print('direct R5 check',direct,flush=True)
        if not Q.eligible(direct):pick='unchanged'
    result=dict(selected=pick,r5=Q.W.config(),control=vars(origin),prior=prev['selected'],
                scores=scores,direct=direct,elapsed_sec=time.monotonic()-start)
    (out/'choice.json').write_text(json.dumps(result,indent=2)+'\n')
    print('selected',pick,'elapsed',round(result['elapsed_sec'],2),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
