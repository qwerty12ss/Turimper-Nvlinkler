"""Short probes only. Search geometry × vocabulary on independent prompts. Never rank with the final holdout."""
from advance import *
from jobs import edits
from diverse import mixed
import configure
def lexical(arm,n):
    assert n in (0,1,2,3) and configure.policy(arm)<100
    v='p'+str(n*100+configure.policy(arm))
    return write(v+'_'+arm.split('_',1)[1],fromtable(arm)) if '_' in arm else v
def mergesets(label,names):
    return [scores(get(label+'-'+key)) for key in names]
def screen(label):
    prev=load('r5-short')
    lex=False  # Geometry first. Compare vocabulary orders separately in lexstage.
    hist=next((x for x in prev['picks'] if configure.policy(x)>=48),'p71')
    v=uniq(['p38',prev['candidate'],hist,'p44','p71','p52'])[:4]
    cross=uniq(v+['p38','p44','p40','p71']+[lexical(x,n) for x in v[:4] for n in (1,2,3)]) if lex else uniq(v+prev['picks'][:4]+['p38','p40','p44','p50','p52','p71','p38_r4z0a'])
    freeze(label+'-initial',dict(lex=lex,arms=cross))
    r=run(label+'-tree',A+B,cross)
    good=shortlist(r,4)
    if lex:
        good+= [next(x['variant'] for x in r if configure.policy(x['variant'])//100==i) for i in [1,2,3]]
    fixed=uniq(['p38',prev['candidate'],hist])
    second=uniq(fixed+good)
    s=run(label+'-screen',C,second)
    stage=joint([r,s])
    stats.save(src/(label+'-intermediate.csv'),stage)
    picks=[x['variant'] for x in stage if x['variant']!='base']
    z=uniq(fixed[:2]+picks[:3])
    if lex:
        z+= [next(x for x in picks if configure.policy(x)//100==i) for i in (1,2,3)]
    shortlist6=uniq(z)
    freeze(label+'-advanced',shortlist6)
    t=run(label+'-transfer',list(more),shortlist6)
    u=run(label+'-edit',list(edits),shortlist6)
    m=run(label+'-mixed',list(mixed),shortlist6)
    rows=joint([r,s,t,u,m])
    stats.save(src/(label+'-joint.csv'),rows)
    good=[x['variant'] for x in rows if qualified(x)]
    alternative=[x['variant'] for x in rows if x['score']>0 and x['saved']>0 and x['loss']<1.5]
    freeze(label+'-selected',dict(best=(good or ['base'])[0],passing=good,backup=alternative))
    log('FINALISTS',rows[:6])
def tune(label):
    from lexstage import stage6
    stage6(label)
    # A safety-stage budget check can resume the preplanned fit on a fresh process.
    if time.time()<=1797393850:localfit(label)
def localfit(label):
    old=load(label+'-lex-winners')
    baseline=old['best']
    if baseline=='base':return
    if time.time()>1797394650:return
    tags={trynear(baseline,label+'n'+str(i),row,step=.024):row for i,row in enumerate(directions())}
    ra=run(label+'-oa',A,list(tags),ref=baseline)
    names=shortlist(ra,5,[baseline])
    rb=run(label+'-ob',B,names,ref=baseline)
    ranked=joint([ra,rb])
    stats.save(src/(label+'-directions.csv'),ranked)
    candidates=[r['variant'] for r in ranked if r['variant']!=baseline and r['saved']>0 and r['weighted']>0][:3]
    if not candidates or time.time()>1797395200:return
    trial=run(label+'-oc',C,candidates,ref=baseline)
    top=joint([ra,rb,trial])
    saved=[r['variant'] for r in top if qualified(r)]
    if not saved or time.time()>1797395420:return
    follow=run(label+'-ox',list(more)+list(edits)+list(mixed),saved[:2],ref=baseline)
    merged=joint([ra,rb,trial,follow])
    stats.save(src/(label+'-tune.csv'),merged)
    freeze(label+'-tuned',[r['variant'] for r in merged if qualified(r)])
def safety(label):
    if not (runs/(label+'-oa')).exists() and time.time()<=1797394650:localfit(label)
    picks=load(label+'-lex-winners')
    tuned=load(label+'-tuned') if (src/(label+'-tuned.json')).exists() else []
    candidates=uniq(tuned[:1]+picks['passing'][:2]+picks['lex'][:1]+['p38',load('r5-short')['candidate']])
    if len(candidates)<2:candidates=uniq(candidates+picks['backup'][:2])
    if time.time()>1797395830:candidates=candidates[:3]
    rankings=run(label+'-validation',D,candidates,n=2)
    allowed=set(picks['passing']+tuned)
    keep=[a for a in rankings if a['variant'] in allowed and a['objective']>0 and a['windows_saved']>0 and a['weighted']>0 and a['worst']>-6]
    winner=(keep[0]['variant'] if keep else 'base')
    freeze(label+'-final',dict(candidate=winner,accepted=bool(keep),compared=candidates,passing=list(sorted(allowed)),fit=hashlib.sha256(struct.pack('<60f',*fromtable(winner))).hexdigest(),tree=hashlib.sha256((engine/'tree7.so').read_bytes()).hexdigest()))
    return winner
def hold(label):
    config=load(label+'-final')
    winner=config['candidate']
    assert config['tree']==hashlib.sha256((engine/'tree7.so').read_bytes()).hexdigest()
    assert config['fit']==hashlib.sha256(struct.pack('<60f',*fromtable(winner))).hexdigest()
    run(label+'-holdout',H,[winner,'p38'],n=3)
if __name__=='__main__':
    phase,label=sys.argv[1:3]
    dict(screen=screen,tune=tune,safety=safety,hold=hold)[phase](label)
