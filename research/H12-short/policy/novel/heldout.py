from screen_history import *
policy={
 'primary':{27:2,28:.5,29:.5,39:-2},
 'upper':{27:2,28:.5,29:.5,39:-1},
 'boost':{27:2,28:.5,29:.5,39:31},
 'simple':{27:2,28:0,29:.5,39:-2},
 'trust':{31:.25,32:.75,33:1.25},
}
lock=HERE/'frozen.json'
import json
s=json.dumps(policy,indent=2)
if not lock.exists():lock.write_text(s)
assert lock.read_text()==s
if __name__=='__main__':
    rows=[]
    for name in ('seo','scene','guide','jsonedit'):
        d=Task(name);ref=predict(d,DEFAULT)
        for tag,v in policy.items():
            x=DEFAULT.copy()
            for k,value in v.items():x[k]=value
            a=predict(d,x)
            for part in (('train','inner') if name in ('seo','scene') else ('valid',)):
                b=getattr(d,part);r=a[b]-ref[b]
                stat=dict(task=name,part=part,arm=tag,windows=int(b.sum()),w7ei=int(ref[b].sum()),new=int(a[b].sum()),net=int(r.sum()),win=int((r>0).sum()),loss=int((r<0).sum()),gain=int(r[r>0].sum()),cost=int(-r[r<0].sum()),pct_pt=round(float(r.sum()*100/(7*b.sum())),5),useful=round(float(r.sum()*100/(b.sum()+ref[b].sum())),5))
                rows.append(stat)
                if part=='valid':print(*stat.values())
    with open(HERE/'inverse-evaluation.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
