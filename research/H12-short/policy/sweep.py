from screen import *
s=[Task(x) for x in ('seo','scene')]
names='bonus edge ctxmin inject lstem lside residual_main residual_side stem side bin0 bin1 bin2 bin3 inner suffix width'.split()
ranges=[[.25,.5,.75,1,1.25,1.5,2],[-.65,-.4,-.3,-.25,-.2,-.15,-.1,0,.2],[0.2,.35,1.1,1.5,2.0,2.5,3.8,20],[.5,.75,1,1.25,1.5,2],[-.4,-.2,-.1,-.05,0,.05,.1,.2,.3,.5],[-.4,-.2,-.1,-.05,0,.05,.1,.2,.3,.5],[-.3,-.2,-.1,-.05,0,.05,.1,.2,.3],[-.3,-.2,-.1,-.05,0,.05,.1,.2,.3]]
ranges.extend([[.5,.65,.8,.9,1,1.1,1.2,1.35]]*8+[[1,2,3,4,5,6,7]])
rows=[]
for i,choices in enumerate(ranges):
    subset=[]
    for val in choices:
        pol=DEFAULT.copy();pol[i]=val
        scores=[d.score(d.predict(pol)[0],'train') for d in s]
        row=dict(feature=names[i],value=val,seo=scores[0]['net'],scene=scores[1]['net'],train=round(sum(x['useful'] for x in scores)/2,4),both=min(x['net'] for x in scores))
        subset.append(row)
    rows.extend(subset)
    print(names[i],[(x['value'],x['seo'],x['scene']) for x in subset],flush=True)
save('one-factor.csv',rows)
