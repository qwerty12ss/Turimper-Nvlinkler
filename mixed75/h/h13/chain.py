"""Interleaved agent steps and cancellation checks. Run only on an idle private H13."""
import re,http.client,time,csv,os,sys,hashlib,struct,json,secrets
from cases import C,E,H,raw,requests,Case,data_at,Keep,jobs,write_run,last
from tables import save
assert C.BASE=='http://127.0.0.1:18753' and (E/'apc13-mode').read_text().strip()=='2'
assert not (E/'.apc13-current').exists() and (H/'final.ok').exists()
s=requests.Session()
s.trust_env=False
s.headers['Authorization']='Bearer '+(E/'state/key').read_text().strip()
C.memory()
data=data_at(128)
from eviction import probe
resume='--only-cancel' in sys.argv
if not resume:probe(s,data)
salt=(H/'salt128').read_text() if resume else secrets.token_hex(24)
(H/'salt128').write_text(salt)
(H/'hist128.json').write_text(json.dumps(['fox','fields']))
cache=[]
seen=Keep()
from tables import read
checks={r['case']:r['id_hash'] for r in read('final128') if r['phase']=='clean' and r['mode']==0}
records=[]
table=H/'tables'/('cancel.csv' if resume else 'chain.csv')
def finished(log):
    m=re.findall(r'SM75 H finished.*?chunks (\d+) graphs (\d+) wide (\d+).*?mismatch (\d+)',log)
    assert len(m)==1,m
    return list(map(int,m[0]))
run=secrets.token_hex(3)
def one(mode,job,role,trial,phase='clean'):
    tag=f'link-{run}-{len(records):03d}-{mode}-{job}'
    folder=raw/tag;folder.mkdir()
    case=Case(job,'F',jobs[job],cancel=role=='abort_decode')
    write_run(mode,128,phase,folder)
    pos=C.flags()
    r=C.run_case(s,data,case,salt,cache,seen)
    log=C.peek(pos)
    row=dict(mode=mode,trial=trial,role=role,job=job,tag=tag,accepted=r.get('accepted'),drafted=r.get('drafted'),aborted=r.get('abort_observed'),ttft=1000*r['ttft_s'],wall=1000*r['wall_s'],reuse=log.count('H13 resident'),verifies=log.count('H13 bitwise audit'))
    if case.cancel:
        chunks,steps,wide,err=finished(log)
        expected=next(int(x['graph_steps']) for x in read('final128') if x['phase']=='clean' and x['case']==job)
        row.update(early_close=r['closed_early'],chunks=chunks,steps=steps,expected_steps=expected,received=r['received'],idle=not C.busy(C.metrics(s)))
        assert r['closed_early'] and row['idle'] and 0<steps<expected and err==0 and chunks==1 and 0<r['received']<152
    else:
        ids,txt,_=seen.last
        sha=hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()
        valid=True
        if job=='fields':
            try:
                f=json.loads(txt.strip().strip('`').removeprefix('json').strip())
                valid=str(f['ticket'])=='583' and f['severity'].lower()=='medium' and f['needs_retry'] is True
            except Exception:valid=False
        if job=='fox':valid=r['answer_ok']
        assert r['stopped'] and not r['preemptions'] and r['usage_ok'] and r['prompt_ids_equal'] and r['mismatch']==0
        row.update(cached=r['cached'],ids=len(ids),same=checks.setdefault(job,sha)==sha,valid=valid)
        if phase=='verify':assert row['verifies']==4
        if role=='cold':
            r.update(k=128,phase='cold',tag=tag,mode=0,id_hash=sha,text_hash=hashlib.sha256(txt.encode()).hexdigest(),
                     reuse=row['reuse'],verifies=row['verifies'],
                     verified138=all(f'H12 tree 138 rank {i} ' in log and f'H12 lex 138 rank {i} base 38 requested 1 active 1' in log for i in [0,1]))
            assert r['cached']==0 and r['verified138']
            for g in [0,1]:
                r[f'gpu{g}']=json.loads(last(g))
                assert r[f'gpu{g}']['name']==tag
            dest=H/'results/chain128'
            dest.mkdir()
            (dest/'results.jsonl').write_text(json.dumps(r)+chr(10))
            (dest/'done').touch()
    records.append(row)
    save(table,records)
    print(job,role,trial,mode,str(row.get('same','-')),row.get('valid'),row.get('cached'),row['reuse'],row['verifies'],round(row['wall']),flush=True)
    if len(cache)>4:cache.pop(0)
    return row
def abort_prefill():
    # A separate isolated prefix. Close only this client's connection after
    # observing at least one active prefill chunk, before the LM projection.
    tag=f'link-{run}-abortprefill'
    folder=raw/tag;folder.mkdir()
    write_run(4,128,'time',folder)
    case=Case('fox','F',jobs['fox'])
    body=data.body(case,secrets.token_hex(24))
    before=C.metrics(s)
    assert not C.busy(before)
    pos=C.flags()
    conn=http.client.HTTPConnection('127.0.0.1',18753,timeout=30)
    conn.request('POST','/v1/chat/completions',body=body,headers={'Content-Type':'application/json','Authorization':s.headers['Authorization']})
    start=time.monotonic()
    try:
        while time.monotonic()-start<6:
            log=C.peek(pos)
            if 'Prefill FP8 hot rows' in log:break
            time.sleep(.025)
        time.sleep(1.)
    finally:conn.close()
    after,d=C.complete(s,before,True)
    time.sleep(.25)
    log=C.peek(pos)
    rec=[json.loads(last(g)) for g in (0,1)]
    ok=all(t.get('name')==tag and 'handoff' not in t['ms'] and 'prepared' in t['ms'] and 'unpack' in t['ms'] for t in rec)
    result=dict(mode=4,trial=0,role='abort_prefill',job='fox',tag=tag,aborted=bool(d.get('finished_abort',0)),reuse=log.count('H13 resident'),partial=ok,rows_log_lines=log.count('Prefill FP8 hot rows'))
    chunks,steps,wide,err=finished(log)
    result.update(chunks=chunks,steps=steps,idle=not C.busy(C.metrics(s)))
    result['partial']=ok and 0<chunks<29 and steps==0 and err==0 and result['idle']
    records.append(result);save(table,records)
    print(result,flush=True)
if not resume:
    one(0,'fox','cold',0,'time')
    for i,seq in enumerate([(0,2,3,4),(4,3,2,0),(2,0,4,3),(3,4,0,2)]):
        for mode in seq:
            one(mode,'fields','tool',i)
            one(mode,'fox','next',i)
one(4,'fox','prime',0,'time')
one(4,'fields','abort_decode',0,'time')
one(4,'fox','check_decode',0,'verify')
abort_prefill()
one(4,'fox','check_prefill',0,'verify')
one(4,'fox','check_resume',0,'verify')
assert all(r.get('same',True) and r.get('valid',True) for r in records)
assert records[-3]['partial'] and records[-2]['reuse']==0 and records[-1]['reuse']==2
print('ALL PASS')
