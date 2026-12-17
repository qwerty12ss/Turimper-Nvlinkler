"""Independent matched comparison. Does not read the reserved cases until holdout is complete."""
from pathlib import Path
import join,json,sys,os,statistics as st,csv,math,itertools,numpy as np
from jobs import extra,more,edits
from diverse import mixed
root=Path(__file__).parent.resolve()
runs=root/'runs'
def read(key):return json.loads((root/(key+'.json')).read_text())
def ready(name):return (runs/name/'done').exists()
aa='sql artword color trail review hash pylist text cost graph html log'.split()
cc,dd,hh=list(extra)[:8],list(extra)[8:16],list(extra)[16:]
groups=dict(AB=aa,C=cc,transfer=list(more),edit=list(edits),mixed=list(mixed),D=dd,H=hh)
assert len(set(sum(groups.values(),[])))==68
def series(prefix,labels):return [prefix+'-'+key for key in labels.split() if ready(prefix+'-'+key)]
def events():
    data=[]
    for src in ['h10','r1','r3','r4','r5','r6']:
        suite=src+'-events'
        if not ready(suite):continue
        for tag,cases in join.table([suite]).items():
            for dev in range(2):
                result=[]
                windows=[]
                for name,rows in cases.items():
                    for x in rows:
                        a=np.load(runs/suite/f"g{dev}-{x['idx']}.npy")
                        assert np.isfinite(a).all() and (a>0).all()
                        result.extend(a)
                        windows.append(x['windows'])
                z=np.array(result)
                data.append(dict(suite=suite,arm=tag,gpu=dev+3,cases=len(cases),events=len(z),windows=sum(windows),mean=z.mean(),median=np.median(z),p90=np.percentile(z,90),p99=np.percentile(z,99)))
    if data:join.save(root/'draft-events.csv',data)
    return data
def gather(suites,subset):
    return join.table(suites,subset=set(subset))
def collect():
    assert ready('h10-short')
    final=ready('r6-holdout')
    locked=read('r6-final')['candidate'] if (root/'r6-final.json').exists() else None
    if not final:groups.pop('H',None)
    allowed=sum(groups.values(),[])
    r5=read('r5-short')['candidate']
    names={'H10':(['h10-short'],'base'),'H11K':(['h11k-all','h11k-extra'],'base'),'R1':(['r1-equal'],'base'),'R3':(['r3-tree'],'base'),'R4':(series('r4','tree screen transfer'),'p38'),'R5-base':(series('r5','tree screen transfer edit'),'base'),'R5':(series('r5','tree screen transfer edit'),r5)}
    if locked:
        ss=series('r6','tree screen transfer edit mixed lex-ab lex-c lex-more lex-edit lex-mixed oa ob oc ox validation completion holdout')
        names.update({'R6-base':(ss,'base'),'R6-p38':(ss,'p38'),'R6':(ss,locked)})
    cache={}
    def table(n):
        names,v=n
        if tuple(names) not in cache:cache[tuple(names)]=gather(names,allowed)
        return cache[tuple(names)].get(v,{})
    models={k:table(v) for k,v in names.items()}
    for k,data in models.items():
        for label,seq in data.items():join.normalize(seq+models['H10'][label])
    sets=dict(groups)
    sets['first20']=aa+cc
    sets['first40']=aa+cc+list(more)+list(edits)
    sets['search52']=sets['first40']+list(mixed)
    sets['public28']=aa+cc+dd
    if final:
        sets['shared36']=aa+cc+dd+hh
        sets['all68']=sets['shared36']+list(more)+list(edits)+list(mixed)
    results=[];percase=[];overview=[]
    for k,labels in sets.items():
        allmodels={tag:{q:val[q] for q in labels} for tag,val in models.items() if set(labels)<=set(val)}
        for tag,data in allmodels.items():
            samples=[join.normalize(data[q]) for q in labels]
            row=join.aggregate(samples)
            ttft=st.mean(st.mean(r['ttft_s'] for r in data[q]) for q in labels)
            ipp=st.mean(s['prompt']-s['cached'] for s in samples)
            overview.append(dict(group=k,model=tag,variant=names[tag][1],**row,ttft_mean=ttft,warm_suffix=ipp,effective_suffix_tps=ipp/row['pp'],ttft_plus_decode=ttft+st.mean(s['decode_s'] for s in samples)))
            for ref in ('H10','H11K','R5-base','R5','R6-base','R6-p38'):
                if ref==tag or ref not in allmodels:continue
                if ref!='H10' and not (tag.startswith('R6') or (tag=='R5' and ref in ('H11K','R5-base'))):continue
                c=join.compare(allmodels[ref],data)
                results.append(dict(group=k,model=tag,against=ref,arm=names[tag][1],**c))
            if k in groups:
                for q,s in zip(labels,samples):
                    base=join.normalize(allmodels['H10'][q])
                    t=join.aggregate([s])
                    percase.append(dict(group=k,case=q,model=tag,arm=names[tag][1],**t,delta_pct=100*(base['decode_s']/s['decode_s']-1),id_hash_equal=s['ids_sha256']==base['ids_sha256'],text_hash_equal=s['text_sha256']==base['text_sha256'],cached=s['cached'],input=s['prompt']))
    join.save(root/'matched.csv',results);join.save(root/'matched-cases.csv',percase);join.save(root/'matched-stats.csv',overview)
    print('model / covered cases',[(k,len(v)) for k,v in models.items()])
    for r in results:
        if r['model'] in ('R5','R6') and r['group'] in ('first40','all68','H','shared36') and (r['against']=='H10' or r['group']!='first40'):
            print(r['group'],r['model'],r['against'],*(round(r[k],3) for k in ('window','accept','tps','delta','low','high','faster','ref_windows','windows')))
def all_id():
    if not ready('r6-holdout'):return
    ref=join.table(['h10-short'])['base']
    audit=[]
    for p in sorted(runs.glob('*/done')):
        if not p.parent.name.startswith(('r1-','r3-','r4-','r5-','r6-','h11k-','h10-','short-rank')):continue
        rows=[r for r in join.items(p.parent.name) if r['case'] in ref]
        if not rows:continue
        def dif(keys):
            return sum(any(ref[r['case']][0][key]!=r[key] for key in keys) for r in rows)
        audit.append(dict(suite=p.parent.name,cases=len(set(r['case'] for r in rows)),arms=len(set(r['variant'] for r in rows)),calls=len(rows),tokens=sum(x['generated'] for x in rows),windows=sum(x['windows'] for x in rows),id_mismatch=dif(['ids_sha256']),visible_mismatch=dif(['text_sha256']),input_len_cache_mismatch=dif(['prompt','cached','image_tokens'])))
    join.save(root/'id-audit.csv',audit)
    print('all short', {k:sum(r[k] for r in audit) for k in ('calls','tokens','windows','id_mismatch','visible_mismatch','input_len_cache_mismatch')})
if __name__=='__main__':
    events()
    if ready('h10-short'):collect()
    all_id()
