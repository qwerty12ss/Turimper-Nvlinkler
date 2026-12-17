from sixth import *
from stress import probe
def diagnostic():
    label='r6'
    assert (runs/(label+'-holdout')/'done').exists()
    decision=load(label+'-final')
    winner=decision['candidate']
    arms=uniq(['base',winner,'p38','p38_r4z0a','p138_r4z0a','p338_r4z0a','turn_lex'])
    assert len(arms)<=7
    remain=1797396920-time.time()
    # Wall-clock budget only. No change to per-response generation settings.
    n=int(min(len(probe),max(0,(remain-115)//(len(arms)*6))))
    if n<6 or time.time()>1797396750:return
    selected=[list(probe)[i] for i in [0,6,1,7,5,11,3,10,2,8,4,9,12,14,13,15][:n]]
    twice=2 if remain>len(arms)*len(selected)*2*5.45+130 else 1
    log('FINAL DIAGNOSTIC',n,arms,twice)
    run(label+'-scripts',selected,arms,n=twice)
    # Independent salt, reverse both orders. Limit the series by time, never an answer.
    rows=get(label+'-scripts')
    check(rows)
    point=time.time()
    if point>=1797396720:return
    per={q:[r for r in rows if r['case']==q] for q in selected}
    est=lambda q:st.mean(x['ttft_s']+x['decode_s'] for x in per[q])+.60
    extra=1797396920-point-60
    back=[]
    for q in reversed(selected):
        extra-=est(q)*len(arms)*1.12
        if extra<0:break
        back.append(q)
    if len(back)<4:return
    plan=1
    if len(back)==len(selected) and extra>sum(est(q)*len(arms)*1.12 for q in back):plan=2
    log('FINAL SWITCHBACK',len(back),len(arms),plan)
    run(label+'-confirm',back,arms[::-1],n=plan,ref=arms[-1])
    check(rows+get(label+'-confirm'))
if __name__=='__main__':diagnostic()
