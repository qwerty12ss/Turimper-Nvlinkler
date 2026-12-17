"""Causal prior-window proposals, local sensitivity and bounded selection on disjoint short series."""
from search import *
from jobs import more
from itertools import chain
def load(n):return json.loads((src/(n+'.json')).read_text())
def uniq(l):return list(dict.fromkeys(l))
def joint(stages):
    count=len(stages)
    by={}
    for s in stages:
        for i in s:by.setdefault(i['variant'],[]).append(i)
    ranked=[]
    for arm,k in by.items():
        if len(k)!=count:continue
        # The same per-task objective is used across A+B, C, and the additional transfer screen.
        r=dict(variant=arm,score=st.mean(a['objective'] for a in k),worst=min(a['worst'] for a in k),weighted=st.mean(a['weighted'] for a in k),saved=sum(a['windows_saved'] for a in k),loss=max(-a['weighted'] for a in k))
        ranked.append(r)
    return sorted(ranked,key=lambda r:-r['score'])
def qualified(row):
    return row['score']>0 and row['weighted']>0 and row['saved']>0 and row['worst']>-6 and row['loss']<=.35
def primary(label,limit):
    arms=uniq(['p3','p16','p22','p24','p26']+['p'+str(i) for i in range(30,limit+1)]+load('r3-fit-candidates'))
    ra=run(label+'-tree',A+B,arms)
    cand=uniq(shortlist(ra,5)+['p3','p24'])
    freeze(label+'-ab-picks',cand)
    rb=run(label+'-screen',C,cand)
    q=joint([ra,rb])
    stats.save(src/(label+'-joint.csv'),q)
    guarded=[r['variant'] for r in q if qualified(r)]
    best=(guarded or ['base'])[0]
    freeze(label+'-control',dict(best=best,passing=guarded))
def directions(n=16):
    # Hadamard design. The constant term is excluded and each axis takes both signs.
    return [[(-1 if (i & j).bit_count()%2 else 1) for j in (1,2,4,8,3,5,6,9,10,12)] for i in range(n)]
def fromtable(k):
    z=fits/(k+'.bin')
    return struct.unpack('<60f',z.read_bytes()) if z.exists() else theta
def trynear(best,prefix,delta,step=.035):
    vals=list(fromtable(best))
    key=best.split('_')[0] if best!='base' else 'p0'
    for i in range(8,56):
        depth=i//8;edge=(i//4)%2;conf=i%4
        vec=(1 if edge else -1,(depth-3.5)*.4,(conf-1.5)/1.5, (1 if edge else -1)*(conf-1.5)/1.5, int(depth==1),int(depth>3))
        change=sum(a*b for a,b in zip(vec,delta[4:]))*.5
        vals[i]=max(.10,min(1,vals[i]*(1+step*change)))
    for i in range(4):vals[56+i]=max(-.45,min(.45,vals[56+i]+step*delta[i]))
    return write(key+'_'+prefix,vals)
def design(label):
    baseline=load(label+'-control')['best']
    probes=directions()
    tags={trynear(baseline,label+'h'+str(i),row):row for i,row in enumerate(probes)}
    ra=run(label+'-oa',A,list(tags),ref=baseline)
    names=shortlist(ra,6,[baseline])
    rb=run(label+'-ob',B,names,ref=baseline)
    ranked=joint([ra,rb])
    stats.save(src/(label+'-directions.csv'),ranked)
    candidates=[r['variant'] for r in ranked if r['variant']!=baseline and r['saved']>0 and r['weighted']>0][:3]
    if not candidates:candidates=[r['variant'] for r in ranked if r['variant']!=baseline][:2]
    selected=[]
    for i,k in enumerate(candidates):
        selected+=[trynear(baseline,label+'z'+str(i)+ab,tags[k],s) for s,ab in [(.018,'a'),(.055,'b')]]
    if len(candidates)>1:
        selected.append(trynear(baseline,label+'blend',[st.mean(tags[k][i] for k in candidates) for i in range(10)]))
    choices=uniq(candidates+selected)
    freeze(label+'-directions',choices)
    r=run(label+'-pool',A+B,choices+[baseline])
    names=shortlist(r,4,[baseline])
    q=run(label+'-oc',C,uniq(names+[baseline]))
    combined=joint([r,q])
    stats.save(src/(label+'-pooled.csv'),combined)
    tops=[r['variant'] for r in combined if qualified(r)]
    freeze(label+'-eligible',dict(best=baseline,picks=tops))
def transfer(label):
    names=load(label+'-control')['passing'][:3]
    preferred=load(label+'-eligible')['picks'][:3]
    candidates=uniq(names+preferred+['p3','p24'])
    freeze(label+'-transfer-tags',candidates)
    screen=run(label+'-transfer',list(more),candidates)
    passers=[r['variant'] for r in screen if r['objective']>0 and r['weighted']>0 and r['windows_saved']>0 and r['worst']>-6]
    freeze(label+'-transfer-select',passers)
if __name__=='__main__':
    phase,label=sys.argv[1:3]
    if phase=='primary':primary(label,int(sys.argv[3]))
    elif phase=='design':design(label)
    elif phase=='transfer':transfer(label)
    else:raise ValueError(phase)
