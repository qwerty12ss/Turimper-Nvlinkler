"""One aggregate measurement per contiguous agent run. No metric polling between requests."""
from live18 import *
from stats18 import summary,read
import csv
class Actions:
    def __init__(self,name):
        self.base=raw/name
        self.base.mkdir()
        self.status=[]
    def execute(self,project,sid,fn):
        path=self.base/(project+sid)
        if not path.exists():
            path.mkdir()
            shutil.copyfile(sources[project],path/sources[project].name)
        target=path/'test_regression.py'
        action=fn['name']
        if action=='read_source':return (path/sources[project].name).read_text()
        if action=='write_tests':return target.write_text(json.loads(fn['arguments'])['code'])
        if action=='read_tests':return target.read_text()
        assert action=='run_tests'
        result,ok=run(path)
        self.status.append(ok)
        return result

def one(agent,rec,tools_run):
    project,sid,task=rec['p'],rec['s'],rec['task']
    ref=rec['row']
    salt=agent.salts.setdefault((project,sid),secrets.token_hex(24))
    body=dict(task,model='q4-fp8',stream=True,temperature=0,top_p=1,seed=7,reasoning_effort='high',cache_salt=salt,
              stream_options={'include_usage':True},chat_template_kwargs={'enable_thinking':True},return_token_ids=True)
    ids=[];calls={}
    tt=visible=finish=prompt=usage=ticket=None
    start=clock()
    if agent.bank:
        ticket=agent.bank.begin('agent',project,sid,agent.auth,salt)
        hdr=ticket.headers
    else:
        account=auth.mac(agent.key,'h18/tokenizer','agent',project,sid)
        hdr={auth.HEADER:auth.issue(auth.read_key(),'agent',account,agent.auth,salt)}
    prep=clock()-start
    try:
        done=False
        with agent.s.post(C.BASE+'/v1/chat/completions',json=body,headers=hdr,stream=True,timeout=(15,None),allow_redirects=False) as res:
            res.raise_for_status()
            for line in res.iter_lines(chunk_size=65536):
                if not line.startswith(b'data:'):continue
                if line[5:].strip()==b'[DONE]':done=True;break
                out=json.loads(line[5:])
                assert 'error' not in out
                if out.get('usage'):usage=out['usage']
                if out.get('prompt_token_ids'):prompt=out['prompt_token_ids']
                for ch in out.get('choices') or ():
                    new=ch.get('token_ids') or []
                    if new and tt is None:tt=clock()-start
                    ids+=new
                    d=ch.get('delta') or {}
                    if (d.get('content') or d.get('tool_calls')) and visible is None:visible=clock()-start
                    for item in d.get('tool_calls') or ():
                        fn=calls.setdefault(item['index'],dict(name='',arguments=''))
                        for k in fn:fn[k]+=((item.get('function') or {}).get(k) or '')
                    if ch.get('finish_reason'):finish=ch['finish_reason']
        end=clock()
        assert done and usage and len(ids)==usage['completion_tokens'] and prompt and len(prompt)==usage['prompt_tokens']
        assert finish==ref['finish'] and digest(ids)==ref['id_hash'] and digest(prompt)==ref['prompt_hash']
        assert usage['prompt_tokens_details']['cached_tokens']==ref['cached']
        for _,fn in sorted(calls.items()):tools_run.execute(project,sid,fn)
        post_tool=clock()
        if ticket:
            assert ref['source']==ticket.source
            assert agent.bank.finish(ticket,finish)!=ticket.initial
        ready=clock()
    finally:
        if ticket and not ticket.closed:agent.bank.finish(ticket,'error')
    return dict(prep=prep,tool=post_tool-end,wait=ready-post_tool,stream=end-start,ttft=tt,visible=visible or 0)
def measure(trace,arm,name):
    agent=Agent(arm,name)
    work=raw/trace
    rows=list(map(json.loads,(work/'requests.jsonl').read_text().splitlines()))
    actions=Actions(name)
    variant=config(actions.base,arm,False)
    before=C.metrics(agent.s)
    assert not C.busy(before)
    pos=(E/'engine.log').stat().st_size
    start=clock()
    stats=[one(agent,r,actions) for r in rows]
    elapsed=clock()-start
    remaining=clock()+5
    while True:
        after=C.metrics(agent.s)
        d={k:v-before.get(k,0) for k,v in after.items()}
        if d['request_success_total']==len(rows) and not C.busy(after):break
        assert clock()<remaining
        time.sleep(.025)
    assert actions.status==[3,4,11,18,0,0,1,2,5,7],actions.status
    assert not d['num_preemptions_total']
    for _ in range(50):
        log=C.peek(pos)
        if log.count('SM75 H finished')==len(rows):break
        time.sleep(.02)
    assert log.count(' mismatch 0')>=len(rows) and log.count('SM75 H finished')==len(rows)
    for r in (0,1):
        assert log.count(f'H17 direct {r} {variant}')==len(rows)
        assert log.count(f'H18 written {r} 1')==len(rows)*bool(agent.bank)
    decode=d['request_decode_time_seconds_sum']
    n=sum(r['row']['generated']-1 for r in rows)
    windows=d['spec_decode_num_drafts_total']
    pct=100*d['spec_decode_num_accepted_tokens_total']/d['spec_decode_num_draft_tokens_total']
    row=dict(name=name,arm=arm,n=len(rows),tokens=n+len(rows),wall_s=elapsed,decode_s=decode,prefill_s=d['request_prefill_time_seconds_sum'],
             windows=windows,tps=n/decode,pct=pct,window_ms=decode*1000/windows,**{k:sum(r[k] for r in stats) for k in stats[0]})
    with (D/'results/continuous.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print('END',name,round(row['wall_s'],3),round(row['wait'],4),round(pct,3),round(row['tps'],2),windows,flush=True)
    if agent.bank:agent.bank.close()
    agent.s.close()
if __name__=='__main__':
    for arm in sys.argv[2].split(','):measure('real1',arm,sys.argv[1]+arm)
