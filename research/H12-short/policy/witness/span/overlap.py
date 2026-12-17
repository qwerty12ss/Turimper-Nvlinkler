"""Separate isolated effects from overlapping wins, no policy chosen by future outcome."""
from selftest import *
from itertools import combinations
def run():
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=task(name)
        scores={}
        for arm in (40,50,52,64,66,68,70,71):
            v=param(arm)
            scores[arm]=linked(d,v)
            v[67]=31
            scores[arm+100]=linked(d,v)
        for tag in ('train','inner') if name in ('seo','scene') else ('valid',):
            idx=getattr(d,tag)
            for x,y in [*combinations((40,50,52,64,66,68,70,71),2),*((i,i+100) for i in (40,50,52,64,66,68,70,71))]:
                a=scores[x][idx]-scores[40][idx];b=scores[y][idx]-scores[40][idx]
                rows.append(dict(name=name,split=tag,n=len(a),a=x,b=y,old=int(scores[40][idx].sum()),netA=int(a.sum()),netB=int(b.sum()),better=int((b>a).sum()),worse=int((b<a).sum()),shared_improved=int(((a>0)&(b>0)).sum()),oracle=int(np.maximum.reduce([a,b,np.zeros_like(b)]).sum())))
    save('witness/span/overlap.csv',rows)
    for x,y in ((40,50),(40,52),(50,52),(52,66),(52,71),(66,71),(40,140),(50,150),(52,152),(66,166),(71,171)):
        g=[r for r in rows if r['a']==x and r['b']==y]
        def tab(s):
            return [sum(r[k] for r in g if r['split']==s) for k in ('netA','netB','better','worse','oracle')]
        print(x,y,*[tab(k) for k in ('train','inner','valid')])
if __name__=='__main__':run()
