"""Private post-speed tests. Run after the exact 128K prime and the profile."""
from exact import *
import http.client,csv
assert (H/'six.done').exists() and (H/'results/links14confirm128').is_dir()
assert C.BASE=='http://127.0.0.1:18759' and not (E/'.apc13-current').exists()
s=requests.Session()
s.trust_env=False
s.headers['Authorization']='Bearer '+(E/'state/key').read_text()
C.memory()
k=128
data=data_at(k)
test=Case("fox","F",jobs["fox"])
tok=I.mat.encoding()
tokens=tok.encode_ordinary(data.post)
n=len(tokens)
for step in range(12):
    error=k*1024-len(data.render(test)[0])
    if not error:break
    n+=error
    data.post=tok.decode((tokens+tokens[:400])[:n],errors="ignore")
assert len(data.render(test)[0])==131072
salt=(H/'salt128').read_text()
cache=[(test,data.render(test)[0])]
seen=Keep()
control=json.loads((H/'results/f128/results.jsonl').read_text().splitlines()[0])
records=[]
def request(role,phase):
    tag='cancel15-'+role+'-'+secrets.token_hex(4)
    folder=raw/tag
    folder.mkdir()
    write_run(18,k,phase,folder)
    s.headers[HEADER]=issue(read_key(),'short',str(k),s.headers['Authorization'],salt)
    before=C.metrics(s)
    assert not C.busy(before)
    pos=C.flags()
    if role=='abort_prefill':
        other=secrets.token_hex(24)
        body=data.body(test,other)
        conn=http.client.HTTPConnection('127.0.0.1',18759,timeout=60)
        try:
            headers={'Content-Type':'application/json','Authorization':s.headers['Authorization'],
                     HEADER:issue(read_key(),'short',str(k),s.headers['Authorization'],other)}
            conn.request('POST','/v1/chat/completions',body=body,headers=headers)
            time.sleep(3)
        finally:conn.close()
        C.complete(s,before,True)
        time.sleep(.25)
    else:
        case=Case('fox','F',jobs['fox'],cancel=role=='abort_decode')
        r=C.run_case(s,data,case,salt,cache,seen)
    log=C.peek(pos)
    m,=re.findall(r'SM75 H finished.*?chunks (\d+) graphs (\d+) wide (\d+).*?mismatch (\d+)',log)
    chunks,steps,wide,err=map(int,m)
    row=dict(test=role,chunks=chunks,steps=steps,mismatch=err,repair=log.count('H15 repair'),
             qsa=log.count('H15 tail'),verify=log.count('H13 bitwise audit'),
             idle=not C.busy(C.metrics(s)),ids_equal='',received='')
    print(row,flush=True)
    assert not err and row['idle']
    if role=='abort_prefill':
        assert 0<chunks<29 and steps==0
    elif role=='abort_decode':
        assert r['closed_early'] and chunks==1 and 0<steps<control['graph_steps']
        assert row['repair']==row['qsa']==2
        row.update(received=r['received'])
    else:
        ids,txt,_=seen.last
        sha=hashlib.sha256(struct.pack('<%di'%len(ids),*ids)).hexdigest()
        assert sha==control['id_hash'] and r['answer_ok'] and r['prompt_ids_equal']
        assert r['stopped'] and not r['preemptions'] and r['usage_ok'] and r['cached']==129024
        assert row['verify']>=4
        if role=='after_prefill':assert row['repair']==0
        else:assert row['repair']==row['qsa']==2
        row.update(received=len(ids),ids_equal=True)
    records.append(row)
for role in ('abort_decode','after_decode','abort_prefill','after_prefill','resumed'):
    request(role,'timers' if role.startswith('abort') else 'verify')
with (H/'cancel.csv').open('w') as f:
    writer=csv.DictWriter(f, fieldnames=records[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
print('ALL PASS')
