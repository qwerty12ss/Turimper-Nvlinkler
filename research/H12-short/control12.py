"""Separate causal probes. H12 only. No raw text, secret or token IDs retained."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'H11-tests/apc'))
import time,os,json,secrets,requests
import client as C
from inputs import Case,judge,resume,Data
C.ENG=Path.cwd()
assert C.ENG.name.startswith('tp2-H12-') and (C.ENG/'policy12').read_text().strip()=='0'
C.flags()
data=Data()
folder=C.DIR/('probe-round1-'+time.strftime('%Y%m%d-%H%M%S'))
folder.mkdir(mode=0o700)
state={'complete':False,'mode':'H12','high_only':True}
salts=[secrets.token_hex(24) for i in range(3)]
history=[];seen={};rows=[]
with requests.Session() as s:
    s.trust_env=False
    s.headers['Authorization']='Bearer '+C.read('state/key')
    def send(c):
        row=C.run_case(s,data,c,salts[c.salt],history,seen)
        rows.append(row)
        C.store(folder,rows,state)
        print(c.label,row['cached'],row['received'],row['answer_ok'],row['all_output_ids_match_first'],row['answer_matches_first'],flush=True)
        assert row['cache_safe'] and row['flags_verified'] and not row['preemptions']
    # Preserve the same prefix history as the main APC run but omit the low request.
    for c in [Case('cold'),Case('repeat'),Case('edit','F',judge),Case('replace','I',judge),Case('add','IF',judge),
              Case('direct_high','IF',judge),Case('again','IF',judge),Case('isolated','IF',judge,salt=1),Case('warm_two','IF',judge,salt=1)]:
        send(c)
    # Cancel a long prompt while prefill is still in progress.
    C.flags()
    before=C.metrics(s)
    assert not C.busy(before)
    c=Case('interrupt','F',resume,salt=2)
    raw=data.body(c,salts[2])
    t=time.monotonic()
    with s.post(C.BASE+'/v1/chat/completions',data=raw,headers={'Content-Type':'application/json'},stream=True,timeout=(15,None),allow_redirects=False) as response:
        assert response.status_code==200
        head=time.monotonic()-t
        if head<1.6:time.sleep(1.6-head)
    closed=time.monotonic()-t
    for _ in range(260):
        time.sleep(.15)
        m=C.metrics(s)
        if not C.busy(m) and (m.get('request_success_total',0)>before.get('request_success_total',0) or time.monotonic()-t>5):break
    assert not C.busy(m)
    stats=dict(headers_s=head,closed_s=closed,quiet_s=time.monotonic()-t)
    stats.update({k:m.get(k,0)-before.get(k,0) for k in ('finished_abort','finished_stop','generation_tokens_total','request_success_total')})
    print('abort-control',stats,flush=True)
    state['interrupt']=stats
    history.append((c,data.render(c)[0]))
    send(Case('retry','F',resume,salt=2))
    state['complete']=True
    C.store(folder,rows,state)
