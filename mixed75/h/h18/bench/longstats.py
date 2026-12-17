"""Combine six fresh, unchanged prompts with the stored H15/H17 paired controls."""
from stats18 import *
def rows(path):
    with path.open() as f:return list(csv.DictReader(f))
def metrics(r):
    def total(k):return sum(float(x[k]) for x in r)
    return dict(n=len(r),tok=int(total('generated')),windows=int(total('windows')),accepted=int(total('accepted')),proposed=int(total('proposed')),
           pct=100*total('accepted')/total('proposed'),decode_s=total('decode_s'),tps=(total('generated')-len(r))/total('decode_s'),
           period_ms=1000*total('decode_s')/total('windows'),prefill_s=total('prefill_s'),ttft_s=total('ttft_s'),wall_s=total('wall_s'),vis=total('visible_stream'))
def process():
    ctrl=rows(D.parent/'H17-draft/data/six.csv')
    exp=rows(D/'data/six.csv')
    def key(r):return r['k'],r['task']
    def arm(seq,name,phase='warm'):return {key(r):r for r in seq if r['engine']==name and r['phase']==phase}
    base=[arm(ctrl,'H15'),arm(ctrl,'H17'),arm(exp,'H18')]
    keys=list(base[-1])
    if not keys:return
    emit('historical-controls.csv',[r for r in ctrl if r['phase']=='warm'])
    summary=[];deltas=[]
    for group in base:
        row=metrics([group[k] for k in keys])
        summary.append(dict(engine=group[keys[0]]['engine'],**row))
    for k in keys:
        a,b,c=[g[k] for g in base]
        assert all(a[t]==b[t]==c[t] for t in ('k','task','generated','prompt','cached','image','finish'))
        def num(g,t):return float(g[t])
        def comp(g):return 100*(num(c,'decode_tps')/num(g,'decode_tps')-1)
        def save(g):return int(num(g,'windows')-num(c,'windows'))
        deltas.append(dict(k=k[0],task=k[1],source=c['source'],tokens=c['generated'],t15=a['decode_tps'],t17=b['decode_tps'],t18=c['decode_tps'],
                  speed15=comp(a),speed17=comp(b),saved15=save(a),saved17=save(b),pp17=num(c,'accepted_pct')-num(b,'accepted_pct')))
    emit('historical-total.csv',summary);emit('historical-comparison.csv',deltas)
    for r in summary:print(r['engine'],r['n'],*[round(r[k],3) for k in ['tps','pct','windows','decode_s','wall_s']])
if __name__=='__main__':process()
