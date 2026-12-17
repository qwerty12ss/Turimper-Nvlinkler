from audit12 import *
import collections,hashlib
def small():
    names=series('r6','scripts confirm')
    if not names:return
    stats=[]
    table=join.table(names)
    ref=table['base']
    for k,data in table.items():
        byhead=collections.Counter()
        for case,rows in data.items():
            effective={r['effective'] for r in rows}
            assert len(effective)==1
            byhead[list(effective)[0]]+=1
        z=dict(arm=k,**join.compare(ref,data),routing=json.dumps(dict(byhead),sort_keys=True))
        stats.append(z)
        print(k,z['cases'],z['runs'],*(round(z[t],4) for t in ('window','accept','tps','delta','low','high','faster')),dict(byhead))
    join.save(root/'diagnostics.csv',stats)
    for suite in names:
        a=join.table([suite])
        for k,r in a.items():
            for case,seq in r.items():
                join.normalize(seq+ref[case])
    if len(names)==2:
        a,b=[join.table([suite]) for suite in names]
        checks=[]
        for k,e in b.items():
            for c,g in e.items():
                z=a[k][c]+g
                join.normalize(z)
                checks.append(dict(arm=k,case=c,repeats=len(z),id_equal=1,visible_equal=1,win_unique=len({x['windows'] for x in z}),accepted_unique=len({x['accepted'] for x in z})))
        print('repeat checks',len(checks),sum(z['win_unique']!=1 for z in checks),sum(z['accepted_unique']!=1 for z in checks))
        join.save(root/'reversals.csv',checks)
def lexical_report():
    names=series('r6','lex-ab lex-c lex-more lex-edit lex-mixed')
    case_groups=[('AB',aa),('C',cc),('more',list(more)),('edits',list(edits)),('mixed',list(mixed)),('all',aa+cc+list(more)+list(edits)+list(mixed))]
    result=[]
    for group,keys in case_groups:
        tab=gather(names,keys)
        ctrl=tab['p38_r4z0a']
        for key in ['p138_r4z0a','p238_r4z0a','p338_r4z0a']:
            vals=tab[key];assert set(vals)==set(keys)
            result.append(dict(group=group,arm=key,**join.compare(ctrl,vals),routing=json.dumps(dict(collections.Counter(r['lex_active'] for seq in vals.values() for r in seq)))))
    join.save(root/'lexical.csv',result)
def manifest():
    e=Path(os.environ['er6'])
    assert e.name=='tp2-H12-round6-engine-1216'
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    d=read('r6-final')
    name=d['candidate']
    from configure import policy
    locked=policy(name)
    fit=root/'fits'/(name+'.bin')
    if not fit.is_file():fit=Path(os.environ['ek'])/'draft_fit.bin'
    assert d['fit']==digest(fit) and d['tree']==digest(e/'tree7.so')
    params=dict(suite='R6',arm=name,policy12=locked,fit_sha256=d['fit'],tree_sha256=d['tree'],draft_mode=3,option13=1,model_mode='B',arm_L=True,TP=2,context_profile='128K warm, 1024 image tokens',production_changed=False)
    assert (e/'option13').read_text().strip()=='1'
    (root/'selected-fit.bin').write_bytes(fit.read_bytes())
    (root/'selected-build.json').write_text(json.dumps(params,indent=2))
    names=[p for p in e.iterdir() if p.suffix in ('.so','.choice','.py','.cu','.cuh') and p.is_file()]
    names.extend([e/'lexicon21.u8',e/'map0.bin',e/'map1.bin',e/'method7'])
    (root/'build.sha256').write_text(''.join(f'{digest(f)}  {f.relative_to(e)}\n' for f in sorted(names)))
    activation=[]
    log=(e/'engine.log').read_text(errors='replace')
    for s in ('H12Scale16 cag active cuda:',"H12 lens15 [6, 1, 5] cuda:",'H12 static15 active gate_up 9 cuda:', 'H12 mlp.gate graph 618321 40/40 layers','H12 fused LRU active 4 38/38 layers','H12 HC packed lowrank next 28 14'):
        assert log.count(s)>=2,s
        activation.append(dict(marker=s,count=log.count(s)))
    join.save(root/'r6-active.csv',activation)
if __name__=='__main__':
    lexical_report();small()
    if (root/'r6-final.json').exists():manifest()
