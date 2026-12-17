"""Independent check from the ZIP only. Python standard library. Run python3 verify_archive.py H12-measurements.zip."""
import csv,sys,zipfile,io,json,hashlib,collections,math,statistics
with zipfile.ZipFile(sys.argv[1]) as z:
    for ln in z.read('SHA256SUMS').decode().splitlines():
        code,name=ln.split('  ',1)
        assert hashlib.sha256(z.read(name)).hexdigest()==code,name
    def rows(name):return [r for s in z.read('runs/'+name+'/runs.jsonl').decode().splitlines() if (r:=json.loads(s))['rep']>=0]
    h10={x['case']:x for x in rows('h10-short')}
    decision=json.loads(z.read('r6-final.json'))
    tag=decision['candidate']
    assert len(h10)==68 and tag=='p138'
    checks=('ids_sha256','text_sha256','cached','image_tokens','generated','prompt')
    jobs=collections.defaultdict(list)
    calls=tokens=0
    for p in z.namelist():
        if not p.endswith('runs.jsonl'):continue
        name=p.split('/')[1]
        for x in rows(name):
            if name in ('r6-scripts','r6-confirm'):continue
            base=h10[x['case']]
            assert all(x[k]==base[k] for k in checks)
            assert x['image_tokens']==1024 and x['cached']==129024 and x['ref_equal']
            assert x['drafted']==x['windows']*7 and x['accepted']<=x['drafted']
            calls+=1;tokens+=x['generated']
            if name.startswith('r6-') and x['variant']==tag:jobs[x['case']].append(x)
    assert set(jobs)==set(h10)
    print(calls,tokens,'sequences and tokens checked')
    for key in ['all68','H']:
        subset=set(h10) if key=='all68' else {r['case'] for r in rows('r6-holdout')}
        for exp,g in [('H10',{k:[v] for k,v in h10.items()}),('R6',jobs)]:
            if key=='H' and exp=='R6':assert all(len(g[k])==3 for k in subset)
            def total(field):return sum(statistics.mean(v[field] for v in g[k]) for k in subset)
            th=next(t for t in csv.DictReader(io.StringIO(z.read('matched-stats.csv').decode())) if t['group']==key and t['model']==exp)
            for column,val in [('tokens',total('generated')),('tps',(total('generated')-len(subset))/total('decode_s')),('window',total('decode_s')*1000/total('windows')),('accept',100*total('accepted')/total('drafted')),('pp',total('prefill_s')/len(subset))]:
                assert math.isclose(val,float(th[column]),rel_tol=1e-10),(key,exp,column,val,th[column])
            print(key,exp,len(subset),round(float(th['tps']),4))
    stress=collections.defaultdict(list)
    for n in ('r6-scripts','r6-confirm'):
        for i in rows(n):stress[i['case'],i['variant']].append(i)
    assert sum(len(v)==2 for v in stress.values())==91
    for key,r in stress.items():
        assert all(len(set(a[k] for a in r))==1 for k in (*checks,'accepted','windows'))
    print('PASS')
