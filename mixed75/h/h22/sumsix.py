"""Aggregate matching phases only. TTFT and visibility are arithmetic means, TPS is a ratio."""
from summary import *
def result():
    shots=list(csv.DictReader(open(D/'data/six.csv')))
    table=[]
    for arm,phase in [('H15','warm'),('H19','warm'),('H22P','warm'),('H22','warm'),('H22','cold')]:
        obs=[t for t in shots if (t['engine'],t['phase'])==(arm,phase)]
        if not obs:continue
        for size in ['256','512','all']:
            z=[x for x in obs if size=='all' or x['k']==size]
            if not z:continue
            def plus(k):return sum(float(x[k]) for x in z)
            def avg(k):return plus(k)/len(z)
            tok=int(plus('generated'));decode=plus('decode_s');win=plus('windows')
            row=dict(arm=arm,k=size,phase=phase,requests=len(z),tokens=tok,decode_s=decode,decode_tps=(tok-len(z))/decode,
                win_ms=1000*decode/win,windows=int(win),accepted=int(plus('accepted')),proposed=int(plus('proposed')),pct=100*plus('accepted')/plus('proposed'),
                ttft=avg('ttft_s'),visible=avg('visible_stream'),wall=plus('wall_s'),drain_s=plus('drain_ms')/1000,prefill_s=plus('prefill_s'),
                prefill_tps=(plus('prompt')-plus('cached'))/plus('prefill_s'),cached=int(plus('cached')),image=int(plus('image')),hits=sum(int(x['hit'])>0 for x in z))
            table.append(row)
            if size=='all':print(arm,phase,len(z),tok,*[round(row[k],4)for k in ('decode_tps','windows','win_ms','pct','ttft','visible','wall','drain_s')])
    if table:write('six-summary.csv',table)
if __name__=='__main__':result()
