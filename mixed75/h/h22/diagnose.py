"""Per-position coverage, first misses, clipped windows and margin diagnostics."""
from offline import *
from collections import Counter
import summary
def measure():
    f=Frozen();groups=defaultdict(Counter)
    nwin=nfull=tokens=0
    for r,d in samples():
        i,j,path,ids,gold,parent,hit,avail=fields(d)
        n=d['n']
        tokens+=n.sum()
        nwin+=len(n);nfull+=int((n==8).sum())
        h=as_cpu(d['h'][i,j]);unary=as_cpu(d['unary'][i,j])
        c=f.pre[parent,None]*f.post[ids]
        edge=unary+dot_rows(c,h@f.p.T)
        rank=(edge.numpy()>edge.numpy()[np.arange(len(i)),hit.argmax(1),None]).sum(1)
        sorted_,_=t.sort(edge,-1,descending=True)
        margin=(sorted_[:,0]-sorted_[:,1]).numpy()
        top=hit.any(1)
        ok=n[i]>j+1
        for g in ('all',r['action']):
            for col in range(7):
                m=j==col
                z=m&(~ok)
                good=avail&(rank==0)
                c=groups[(g,col+1)]
                for k,cond in dict(reached=m,accepted=m&ok,failed=z,missing=z&~top,prior_missing=z&top&~avail,
                        missed_1=z&good,missed_2=z&avail&(rank==1),missed_3_4=z&avail&(rank>=2)&(rank<=3),
                        missed_later=z&avail&(rank>=4),uncertain=z&avail&(margin<.5),overruled=m&ok&~good).items():
                    c[k]+=int(cond.sum())
    rows=[dict(action=key[0],slot=key[1],**v) for key,v in groups.items()]
    summary.write('position.csv',rows)
    assert sum(x['accepted'] for x in rows if x['action']=='all')==tokens-nwin
    tot=sum([c for key,c in groups.items() if key[0]=='all'],Counter())
    print(nwin,nfull,tokens,tot)
    print('one extra upper bound',100*nfull/tokens)
    print('additional verified per window for +20% against H15',1.2*307.234*.014113-float(tokens)/nwin)
if __name__=='__main__':measure()
