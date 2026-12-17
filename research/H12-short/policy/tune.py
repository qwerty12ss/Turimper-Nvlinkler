from screen import *
s=[Task(x) for x in ('seo','scene')]
policies={'D3':DEFAULT}
def add(name,values,base='D3'):
    p=policies[base].copy()
    for k,v in values.items():p[int(k)]=v
    policies[name]=p
for width in [5,6,7]:
    add('W'+str(width),{16:width})
    add('R'+str(width),{16:width,26:0})
for name,vs in [('Stem90',{8:.9}),('Side120',{9:1.2}),('Residual95',{6:-.05}),
                ('History75',{0:.75}),('Inject75',{3:.75}),('Path90',{14:.9}),
                ('Hot60',{24:.6}),('Hot80',{24:.8}),('Decay80',{21:.8}),
                ('Decay90',{21:.9}),('Deep120',{22:1.2}),('Deep80',{22:.8}),
                ('Fresh120',{19:1.2}),('Fresh80',{19:.8}),
                ('NoBigram',{20:-.5}),('Rare150',{25:1.5}),('Rare80',{25:.8})]:
    add(name,vs)
for count in (8,32,128,512):
    for amount in [.8,1.2,.6,1.4]:
        add(f'Last{count}x{amount}',{17:amount,18:count})
rows=[]
def evaluate(names):
    for key in names:
        v=policies[key]
        pred=[d.predict(v)[0] for d in s]
        scores=[d.score(p,part) for part in ('train','inner') for d,p in zip(s,pred)]
        row=dict(policy=key,seo=scores[0]['net'],scene=scores[1]['net'],train=round(sum(x['useful'] for x in scores[:2])/2,4),both=min(x['net'] for x in scores[:2]),seo_inner=scores[2]['net'],scene_inner=scores[3]['net'],inner=round(sum(x['useful'] for x in scores[2:])/2,4))
        rows.append(row)
for width in (4,5,7):
    for res,inj in ((1,1),(1,0),(0,1)):
        add(f'W{width}E{res}I{inj}',{16:width,6:-.05*res,3:1-.25*inj})
evaluate(policies)
for x in rows:print(*x.values())
save('tune.csv',rows)
