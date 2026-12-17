"""Small staged probes, no benchmark suite. Only reads summaries from earlier selection stages."""
from pathlib import Path
import sys,os,time,math,hashlib,random,json,struct,itertools,subprocess,csv,statistics as st
from jobs import extra
import stats
src=Path(__file__).parent.resolve()
logs=Path(os.environ['h12'])
runs=src/'runs'
fits=src/'fits'
engine=Path.cwd()
assert engine.parent==logs.parent and engine.name.startswith('tp2-H12-round') and (engine/'policy12').exists()
original=(Path(os.environ['ek'])/'draft_fit.bin').read_bytes()
assert hashlib.sha256(original).hexdigest()[:16]=='89dc8bfe0aef4b19'
theta=list(struct.unpack('<60f',original))
# Balance domains. Use disjoint short tasks for validation.
A='sql,artword,color,trail,review,hash'.split(',')
B='pylist,text,cost,graph,html,log'.split(',')
C=list(extra)[:8]
D=list(extra)[8:16]
H=list(extra)[16:]
def log(*a):print(time.strftime('%Y-%m-%d %H:%M:%S'),*a,flush=True)
def get(n):
    p=runs/n
    assert (p/'done').exists()
    rows=[json.loads(i) for i in (p/'runs.jsonl').read_text().splitlines() if i]
    return [r for r in rows if r['rep']>=0]
def check(rows):
    tokens={}
    for x in rows:
        key=x['case']
        assert x['ref_equal'] and x['ids_sha256']==tokens.setdefault(key,x['ids_sha256'])
        assert x['cached']>=120000 and x['generated']>=2 and x['drafted']>0 and x['image_tokens']==1024
def scores(rows,ref='base'):
    check(rows)
    names=list(dict.fromkeys(r['variant'] for r in rows))
    out=[]
    for v in names:
        vr=[r for r in rows if r['variant']==v]
        br=[r for r in rows if r['variant']==ref]
        assert br and vr
        def by(a):return {(x['case'],x['rep']):x for x in a}
        a,b=by(vr),by(br)
        assert set(a)==set(b)
        for k,r in a.items():
            assert b[k]['cached']==r['cached'] and b[k]['prompt']==r['prompt'] and b[k]['generated']==r['generated']
        diff=[math.log(b[k]['decode_s']/r['decode_s']) for k,r in a.items()]
        count=[math.log(b[k]['windows']/r['windows']) for k,r in a.items()]
        # Dampen jitter at small N. Reward fewer windows. Penalize the worst quartile.
        means=[.6*x+.4*y for x,y in zip(diff,count)]
        lower=st.mean(sorted(means)[:max(1,len(a)//4)])
        score=100*(.85*st.mean(means)+.15*lower)
        total=lambda r,x:sum(i[x] for i in r)
        pct=lambda r:100*total(r,'accepted')/total(r,'drafted')
        out.append(dict(variant=v,n=len(a),objective=score,win=sum(d>0 for d in diff),fewer=sum(d>0 for d in count),more=sum(d<0 for d in count),speed=100*(math.exp(st.mean(diff))-1),weighted=100*(total(br,'decode_s')/total(vr,'decode_s')-1),delta_pp=pct(vr)-pct(br),windows_saved=total(br,'windows')-total(vr,'windows'),worst=100*(math.exp(min(diff))-1),lower=lower*100))
    return sorted(out,key=lambda r:-r['objective'])
def run(name,cases,arms,n=1,reuse=False,ref='base'):
    if time.time()>1797396750 or (logs/'STOP').exists() or (engine/'STOP').exists():raise SystemExit(90)
    path=runs/name
    variants=list(dict.fromkeys([ref]+arms))
    if not (path/'done').exists():
        assert not path.exists(),path
        cmd=['bash','lab.sh','-B',str(src/'brief.py'),name,','.join(cases),','.join(variants),str(n)]
        log('RUN',name,len(cases),len(variants),n)
        with (logs/(name+'.log')).open('wb') as f:
            subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    stats.summary(path,False)
    rows=get(name)
    assert len(rows)==len(cases)*len(variants)*n and set(x['case'] for x in rows)==set(cases) and set(x['variant'] for x in rows)==set(variants)
    data=scores(rows,ref)
    stats.save(path/'ranking.csv',data)
    log('RESULT',name,[(x['variant'],round(x['objective'],3),x['windows_saved']) for x in data[:4]])
    return data
def write(name,raw):
    f=fits/(name+'.bin')
    packed=struct.pack('<60f',*raw)
    if f.exists():assert f.read_bytes()==packed
    else:f.write_bytes(packed)
    return name
def perturb(arm,index,delta,prefix=''):
    raw=list(theta);key=prefix+index+('m' if delta<0 else 'p')+str(round(abs(delta)*1000))
    if index in ('tm','em','ts','es'):
        i=dict(tm=56,em=57,ts=58,es=59)[index]
        raw[i]=min(.45,max(-.45,raw[i]+delta))
    else:
        for i in range(8,56):
            depth=i//8;side=(i//4)%2;conf=i%4
            var={'depth':(depth-3)/3,'mass':1 if side else -1,'side':side,'tail':int(depth>=4),'confidence':(conf-1.5)/1.5,'unsure':int(conf<2),'sure':int(conf>=2),'shallow':int(depth<3)}[index]
            raw[i]=max(.05,min(1,raw[i]*(1+delta*var)))
    return write(arm+'_'+key,raw)
def fuse(name,items):
    tables=[struct.unpack('<60f',(fits/f'{k}.bin').read_bytes()) for k in items]
    data=[max(.1,min(1.,x+sum(t[i]-x for t in tables))) if i<56 else max(-.45,min(.45,x+sum(t[i]-x for t in tables))) for i,x in enumerate(theta)]
    return write(name,data)
def shortlist(data,n=3,excluding=()):
    return [r['variant'] for r in data if r['variant']!='base' and r['variant'] not in excluding][:n]
def freeze(name,value):
    f=src/(name+'.json')
    text=json.dumps(value,indent=2,sort_keys=True)
    if f.exists():assert f.read_text()==text
    else:f.write_text(text)
    log('LOCK',name,value)
def tree_stage(label,arms):
    initial=run(label+'-tree',A+B,arms)
    top=shortlist(initial,3)
    freeze(label+'-tree-candidates',top)
    tree=run(label+'-treehold',C,top+['p3'])
    best=next((x['variant'] for x in tree if x['variant'] in top+['p3'] and x['objective']>0 and x['windows_saved']>0),'p3')
    freeze(label+'-selected-arm',best)
    return best
def fit_stage(label,best):
    # All control policies still go through the same tree and graph. The fitter can move scores only.
    axes=['em','tm','es','ts','mass','depth','unsure','confidence']
    options=[perturb(best,x,d) for x in axes for d in (-.04,.04)]
    coarse=run(label+'-axis',A,options,ref=best)
    new=shortlist(coarse,6,[best])
    fine=run(label+'-axis-b',B,new,ref=best)
    a={r['variant']:r for r in coarse}
    qual=[r['variant'] for r in fine if r['variant']!=best and r['windows_saved']+a[r['variant']]['windows_saved']>0 and r['objective']+a[r['variant']]['objective']>0]
    shortlist2=qual[:3]
    if not shortlist2:shortlist2=shortlist(fine,2,[best])
    smaller=[]
    for i,tag in enumerate(shortlist2):
        axis=tag.split('_')[-1][:-3]
        delta=-.04 if tag.endswith('m40') else .04
        smaller.extend(perturb(best,axis,d) for d in (delta*.5,delta*1.5))
    combos=[fuse(best+'_'+label+'mix'+str(i),items) for i,items in enumerate(itertools.combinations(qual[:3],2))]
    freeze(label+'-short',shortlist2+smaller+combos)
    r=run(label+'-grid',A+B,shortlist2+smaller+combos,ref=best)
    tops=shortlist(r,3,[best])
    held=run(label+'-fit-c',C,tops+[best])
    fixed=[x['variant'] for x in held if x['variant'] in tops and x['objective']>0 and x['weighted']>0 and x['windows_saved']>0]
    freeze(label+'-fit-candidates',fixed)
    return fixed
def validate(label,arms):
    validation=run(label+'-validation',D,arms,n=2)
    eligible=[r for r in validation if r['objective']>0 and r['windows_saved']>0 and r['weighted']>0 and r['worst']>-5]
    best=eligible[0]['variant'] if eligible else 'base'
    freeze(label+'-final',dict(candidate=best,accepted=bool(eligible),scored=arms))
    return best
if __name__=='__main__':
    phase,label=sys.argv[1:3]
    if phase=='tree':tree_stage(label,sys.argv[3].split(','))
    elif phase=='fit':
        best=json.loads((src/(label+'-selected-arm.json')).read_text())
        fit_stage(label,best)
    elif phase=='valid':
        best=json.loads((src/(label+'-selected-arm.json')).read_text())
        selected=json.loads((src/(label+'-fit-candidates.json')).read_text())
        validate(label,[best,'p3',*selected])
    elif phase=='hold':
        best=json.loads((src/(label+'-final.json')).read_text())['candidate']
        run(label+'-holdout',H,[best,'p3'],n=3)
    else:raise ValueError(phase)
