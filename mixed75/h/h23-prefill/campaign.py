"""Private H23 runner job. Refuse incomplete or inexact samples."""
import statistics as stat,csv,kl,boundary,diagnose
base=18171
scores=[];proofs=[];boundaries=[]
def proof(k,v,p,anchor=None):
    tag=f'fresh{p}k{k}m{v}'
    mark=(W/'engine.log').stat().st_size
    rows=obs(tag,k,v,'audit',2,watch=1 if anchor is None else 2)
    with (W/'engine.log').open('rb') as engine_fp:
        engine_fp.seek(mark)
        markers=[z for z in engine_fp.read().decode(errors='replace').splitlines() if z.startswith(('PP20 policy','C24 active','PP17 routes','PP20 hits','PP20 P ','PP20 F ','PP20 N '))]
    with (F/'data/routes.log').open('a') as fp:
        print(tag,*markers,sep='\n',file=fp)
    flags=0 if v==base else v-23000
    length=k*1024
    rem=length-rows[1]['cached']
    for rank in [0,1]:
        path=1787+(32768 if flags&1 else 0)+(2048 if flags&2 else 0)
        assert f'PP20 policy {rank} {v} {length} {path}' in markers,markers
        assert f'PP20 policy {rank} {v} {rem} {9979 if k!=512 else 0}' in markers,markers
        if flags&4:assert f'C24 active {rank}' in markers
        assert any(z.startswith(f'PP17 routes {rank} 3 {length//4608*30} ') for z in markers)
        if k!=512:assert any(z.startswith(f'PP20 P {rank} {rem} 30 ') for z in markers)
        assert any(z.startswith(f'PP20 F {rank} [{length//4608*80}, {length//4608*(80 if flags&1 else 40)},') for z in markers),markers
    if anchor:
        diagnose.paired(anchor,tag)
        with (F/'data'/f'{anchor}-vs-{tag}.csv').open() as fp:
            tab=list(csv.DictReader(fp))
        assert tab and all(int(t['bytes'])==int(t['direct_bytes']) and int(t['byte_errors'])==int(t['hash_errors'])==0 for t in tab)
        for x,y in zip(read(U/'results'/anchor/'results.jsonl'),rows):
            compare(x,y);proofs.append(kl.compare(x['tag'],y['tag']))
    compare(*rows)
    proofs.append(kl.compare(*[r['tag'] for r in rows]))
    checks=boundary.diff(*[raw/r['tag'] for r in rows])
    assert checks and all(not row[5] and not row[7] for row in checks)
    boundaries.extend(checks)
    diagnose.save(F/'data/vocab23.csv',proofs)
    with (F/'data/boundary23.csv').open('w') as fp:
        cw=csv.writer(fp);cw.writerow('cold warm rank field tensors different_shape comparable_bytes different_hash'.split());cw.writerows(boundaries)
    return tag
def series(k,v,stage):
    times={base:[],v:[]}
    for i,m in enumerate([base,v,v,base] if k!=256 else [v,base,base,v]):
        r=obs(f'{stage}v{v}r{i}k{k}m{m}',k,m,'clean',2)[0]
        times[m].append(r['prefill_s'])
    ref,new=[stat.mean(times[m]) for m in [base,v]]
    gain=100*(ref/new-1)
    scores.append(dict(k=k,phase=stage,mode=v,base_s=ref,new_s=new,gain_pct=gain,goal=gain>=7))
    diagnose.save(F/'data/cold23.csv',[{key:s[key] for key in ('k','phase','mode','base_s','new_s','gain_pct','goal')} for s in scores])
    log('clean gain',scores[-1])
    return gain
def warm(k,v):
    seq=[base,v,v,base,v,base,base,v]*4
    env['M2_SEQ']=','.join(map(str,seq))
    try:
        g=obs(f'warmk{k}m{v}',k,v,'clean',len(seq),keep=1)
        assert [x['pp20_request'] for x in g]==seq
    finally:env.pop('M2_SEQ',None)
    def avg(m,group):return stat.mean(x['ttft_s']*1000 for x in group if x['pp20_request']==m)
    ds=[avg(v,g[j:j+4])-avg(base,g[j:j+4]) for j in range(0,len(g),4)]
    scores[-1].update(old_ms=avg(base,g),new_ms=avg(v,g),mean_delta_ms=stat.mean(ds),ci_half_ms=2.365*stat.stdev(ds)/len(ds)**.5)
    log('warm result',scores[-1])
    diagnose.save(F/'data/paired23.csv',[r for r in scores if 'old_ms' in r])
def group23():
    ref=proof(128,base,'ref')
    choices={}
    for m in (23004,23002,23001):
        proof(128,m,'pilot',ref)
        choices[m]=series(128,m,'trial')
    group=23000+sum(m-23000 for m,g in choices.items() if g>0)
    if group>23000 and group not in choices:
        proof(128,group,'pilot',ref)
        choices[group]=series(128,group,'trial')
    winner=max(choices,key=choices.get)
    log('selection',choices,winner)
    (F/'data/selection.json').write_text(json.dumps(dict(gains=choices,mode=winner)))
    for k in (128,256,512):
        if k!=128:ref=proof(k,base,'ref')
        try:
            if k!=128:proof(k,winner,'pilot',ref)
            proof(k,winner,'again',ref)
        finally:diagnose.release(k)
        series(k,winner,'held')
        warm(k,winner)
    for m in [base,winner]:
        obs(f'links14k128m{m}',128,m,'timers')
    subprocess.run([sys.executable,'-B','timeline.py',str(U),'data'],cwd=F,check=True)
    for k in (128,256,512):
        runs=[obs(f'bits{k}p{j}',k,m,'audit',2) for j,m in [(0,base),(1,winner)]]
        for x,y in zip(*runs):compare(x,y)
try:
    group23()
finally:
    diagnose.analyze()
