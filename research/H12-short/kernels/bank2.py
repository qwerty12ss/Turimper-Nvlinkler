"""Short W2 bank-rotation screen. Strict input, plan, sum and graph checks."""
from pathlib import Path
import ctypes as ct
import sys,time,json
import replay5 as Q
import control7
from gen_bank2 import variants,make
from gen_active13 import variants as active_variants
from bank_cases import windows
from torch import int16
activations={t[0] for t in active_variants()}
codes={t[0] for t in variants()}
prior_classify=Q.classify
prior_packed=Q.packed
def classify(key):
    if key in codes:return 'bank2'
    if key in activations:return 'active13'
    return prior_classify(key)
def packed(key):
    return key in activations or prior_packed(key)

def trial(ranks,case,vs,checks,rounds,stage):
    B=Q.B;C=Q.C;t=Q.torch
    c=B.Pair.__new__(B.Pair);c.streams=C.streams;c.data={};c.out={};c.k=case[0]['k']
    old=B.capture
    schedule=[]
    global_before=len(checks)
    # Keep snapshots independent of the shared alternate output slots.
    for rank in ranks:
        with t.cuda.device(rank.r),t.cuda.stream(rank.s):
            x,y,z=Q.single(rank,case,vs,checks)
            c.data[rank.r]=x
            reference={k:y[k].clone() for k in ('sum','act','rows')}
            metadata=rank.meta.clone()
            for v in vs:
                target=y if v==Q.baseline else z
                c.out[rank.r,v.name]=target
                schedule.append((rank,v,target,reference,metadata))
    assert len(schedule)==len(checks)-global_before
    def inspect(stream,fn,inner):
        i=len(checks)-len(schedule)
        rank,v,y,expected,metadata=schedule.pop(0)
        assert stream is rank.s and checks[i]['variant']==v.name and checks[i]['gpu']==rank.r+3
        y['act'].fill_(float('nan'));y['sum'].fill_(float('nan'))
        captured=old(stream,fn,inner)
        label=(case[0]['k'],rank.r,v.name,'graph')
        Q.exact(y['sum'].view(int16),expected['sum'].view(int16),(*label,'sum'))
        Q.exact(y['act'].view(int16),expected['act'].view(int16),(*label,'act'))
        Q.exact(rank.meta,metadata,(*label,'LRU'))
        # The per-layer usage counters are intentionally cumulative across graph replays.
        Q.exact(y['rows'][:,:Q.STATS],expected['rows'][:,:Q.STATS],(*label,'plan'))
        Q.exact(y['rows'][:,Q.MAPPED:],expected['rows'][:,Q.MAPPED:],(*label,'slots'))
        checks[i].update(graph_bitdiff=0)
        return captured
    B.run=Q.replay;B.capture=inspect
    try:
        records=c.test(vs,'full',rounds,1,1,844434,stage)
        assert not schedule
        return records
    finally:
        B.run=C.orig;B.capture=old


def candidates(origin):
    return [origin]+[Q.Step(f'b{f}_order{o}_fetch{p}',merged=origin.merged,grouped=k)
                     for k,f,o,p in variants()]

def shortlist(screen,vs):
    ordered=sorted(vs[1:],key=lambda v:Q.rank_name(screen,v),reverse=True)
    picked=[vs[0]]+ordered[:2]
    for accept in (lambda v:v.grouped<731000 or v.grouped>=733000,lambda v:731000<=v.grouped<733000):
        if not any(accept(v) for v in picked[1:]):picked.append(next(v for v in ordered if accept(v)))
    return picked

def main(out):
    start=time.monotonic()
    control=control7.prior()
    key=control['grouped'];up=control['merged']
    assert make(key)==(Q.BASE/'bank2.cu').read_text(),'rebuild bank2 for the selected slot 5 code'
    Q.setup(out)
    Q.classify=classify;Q.packed=packed;Q.trial=trial
    Q.baseline=Q.Step(merged=up,grouped=key)
    print('Reference',control,flush=True)
    lib=ct.CDLL(str(Q.BASE/'bank2.so'))
    assert lib.bank2_control()==key
    Q.dispatch2['bank2']=Q.choice13(lib,'bank2_call')
    if classify(up)=='stripes':
        lib2=ct.CDLL(str(Q.BASE/'stripes_p.so'))
        Q.dispatch13['stripes']=Q.choice13(lib2,'stripe13_call')
    if classify(up)=='active13':
        lib2=ct.CDLL(str(Q.BASE/'active13.so'))
        Q.dispatch13['active13']=Q.choice13(lib2,'active13_call')
    vs=candidates(Q.baseline)
    assert len(vs)==25 and len({v.grouped for v in vs})==25 and all(packed(v.merged) for v in vs)
    cases=list(windows())
    assert len(cases)==12
    Q.csvfile(out/'cases.csv',[x[0] for x in cases])
    Q.C.edges(vs,out,Q.static_case)
    ranks=[]
    for r,s in enumerate(Q.C.streams):
        with Q.torch.cuda.device(r),Q.torch.cuda.stream(s):ranks.append(Q.Rank(r,s))
    screen=Q.execute(ranks,[x for x in cases if x[0]['phase']=='screen'],vs,out,'screen',9,start)
    final=shortlist(screen,vs)
    print('bank2 finalists',final,flush=True)
    paired=Q.execute(ranks,cases,final,out,'verify',13,start)
    scores={v.name:Q.aggregate(paired,v) for v in final[1:]}
    for name,q in scores.items():
        print(name,'median, min',round(q['overall']['median'],3),round(q['overall']['floor'],3),
              'hold med',round(q['holdout']['median'],3),'wins',q['holdout']['wins'],'/',q['holdout']['rounds'],
              'hit/miss',round(q['hit']['median'],3),round(q['miss']['median'],3),flush=True)
    winners=[name for name,q in scores.items() if Q.eligible(q)]
    pick=max(winners,key=lambda n:scores[n]['holdout']['median'],default='unchanged')
    result=dict(selected=pick,r5=Q.W.config(),control=control,scores=scores,elapsed_sec=time.monotonic()-start)
    (out/'choice.json').write_text(json.dumps(result,indent=2)+'\n')
    print('selected',pick,'elapsed',round(result['elapsed_sec'],2),flush=True)
if __name__=='__main__':main(Path(sys.argv[1]))
