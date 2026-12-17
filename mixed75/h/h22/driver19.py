"""One resident TP2, one inflight request. No public H18 controls."""
from pathlib import Path
import hashlib,json,os,re,secrets,struct,sys,time,requests
from time import perf_counter as clock
E=Path.cwd()
D=Path(os.environ['X18'])
assert E==Path(os.environ['Z']) and E.name=='tp2-H22-d2-1217'
sys.path[:0]=[str(E),str(D/'src'),str(D.parent/'H11-tests/apc')]
import session14 as auth
from h22_bank import Bank
import council
import h22_protocol as h22
def population(arm):
    return int(arm.split('_')[1]) if arm.startswith('WSP_') and arm.count('_')==2 else 0
import client as C
C.ENG=E
C.BASE='http://127.0.0.1:18769'
raw=Path((D/'root').read_text().strip())
assert raw.parent==Path('/dev/shm') and raw.is_dir()
def digest(xs):
    return hashlib.sha256(struct.pack('<%di'%len(xs),*xs)).hexdigest()
def mask19(arm):
    return int(arm.split('_')[-1]) if '_' in arm else 0
def config(path,arm,audit):
    cfg=dict(mode=2,variant=10,tail15=True,repair15=True,segments=True,duo=True,quick=True,shadow=False,fast_plan=True,
              trace=False,verify=False,name=path.name,gdn14='packed',q14='01',hc14=2,ple14=0,mask19=mask19(arm),variant17=0 if arm.removeprefix('W')=='H15' else 3)
    if audit:cfg['audit']=str(path)
    for f,val in {'policy12':138,'state/mode':'B','which6':'B' if arm.startswith('W') else 'U','active7.json':json.dumps(dict(mode='L',meter=path.name.startswith('event'),audit=audit,path=str(path))),'mode13':json.dumps(cfg),'job':path.name}.items():
        tmp=(E/f).with_suffix('.18tmp')
        tmp.write_text(str(val));tmp.replace(E/f)
    return cfg['variant17']
class Agent:
    def __init__(self,arm,name,audit=False):
        self.name=name
        self.arm=arm
        self.audit=audit
        self.key=secrets.token_bytes(32)
        self.bank=Bank(self.key,arm.removeprefix('W').split('_')[0],raw/('db'+name),experts=population(arm)) if arm.removeprefix('W').split('_')[0] not in ('H15','H17') else None
        self.s=requests.Session()
        self.s.trust_env=False
        self.auth='Bearer '+(E/'state/key').read_text()
        self.s.headers['Authorization']=self.auth
        self.salts={}
    def call(self,idx,project,sid,task):
        tag=f'{self.name}-{idx:03d}'
        path=raw/tag
        path.mkdir()
        variant=config(path,self.arm,self.audit)
        assert not (E/'STOP').exists() and not (E/'profile15').exists()
        before=C.metrics(self.s)
        assert not C.busy(before)
        pos=(E/'engine.log').stat().st_size
        salt=self.salts.setdefault((project,sid),secrets.token_hex(24))
        body=dict(task,model='q4-fp8',stream=True,temperature=0,top_p=1,seed=7,reasoning_effort='high',cache_salt=salt,
                  stream_options={'include_usage':True},chat_template_kwargs={'enable_thinking':True},return_token_ids=True)
        assert not {'max_tokens','max_completion_tokens','reasoning_budget'}&body.keys()
        ids=[];calls={};content=[]
        tt=visible=finish=prompt=usage=ticket=None
        user='agent'
        start=clock()
        if self.bank:
            ticket=self.bank.begin(user,project,sid,self.auth,salt)
            hdr=ticket.headers
            h22.offer(path,ticket.d2,int(os.getenv("H22_BITS","0")),rate=float(os.getenv("H22_RATE","1")),
                      loss=os.getenv("H22_LOSS","soft"),period=int(os.getenv("H22_PERIOD","128")),
                      det=os.getenv("H22_DET","1")=="1",scope=os.getenv("H22_SCOPE","project"),
                      sample=os.getenv("H22_SAMPLE","0")=="1",**({"defer":True} if os.getenv("H22_DEFER")=="1" else {}))
        else:
            account=auth.mac(self.key,'h18/tokenizer',user,project,sid)
            hdr={auth.HEADER:auth.issue(auth.read_key(),user,account,self.auth,salt)}
        prep=clock()-start
        try:
            done=False
            with self.s.post(C.BASE+'/v1/chat/completions',json=body,headers=hdr,stream=True,timeout=(15,None),allow_redirects=False) as res:
                if res.status_code!=200:raise RuntimeError((res.status_code,res.text[:320]))
                for line in res.iter_lines(chunk_size=65536):
                    if not line.startswith(b'data:'):continue
                    if line[5:].strip()==b'[DONE]':done=True;break
                    out=json.loads(line[5:])
                    assert 'error' not in out,str(out.get('error'))[:150]
                    if out.get('usage'):usage=out['usage']
                    if out.get('prompt_token_ids'):prompt=out['prompt_token_ids']
                    for ch in out.get('choices') or ():
                        new=ch.get('token_ids') or []
                        if new and tt is None:tt=clock()-start
                        ids+=new
                        d=ch.get('delta') or {}
                        if d.get('content') or d.get('tool_calls'):
                            if visible is None:visible=clock()-start
                        if d.get('content'):content.append(d['content'])
                        for item in d.get('tool_calls') or ():
                            fn=calls.setdefault(item['index'],dict(name='',arguments=''))
                            for k in fn:fn[k]+=((item.get('function') or {}).get(k) or '')
                        if ch.get('finish_reason'):finish=ch['finish_reason']
            end=clock()
            assert done and usage and len(ids)==usage['completion_tokens'] and prompt and len(prompt)==usage['prompt_tokens'],(done,usage,len(ids),len(prompt or []))
            assert finish in ('stop','tool_calls'),finish
            if ticket:fb=self.bank.finish(ticket,finish,delivered=len(ids) if mask19(self.arm)&1 else None)
            training=h22.accept(path,ids,finish)
            elapsed=clock()-start
        finally:
            if ticket and not ticket.closed:self.bank.finish(ticket,'error')
        _,delta=C.complete(self.s,before,False)
        nums=C.common_metrics(delta)
        checks=C.verify(pos)
        log=C.peek(pos)
        assert checks.get('mismatch')==0 and not nums['preemptions'] and checks['draft_stage3'] and checks['arm_L'],checks
        assert log.count("H14 key "+("B" if self.arm.startswith("W") else "U"))==2
        for r in (0,1):
            assert f'H19 active {r} {mask19(self.arm)} ' in log
            assert f'H17 direct {r} {variant}' in log and f'H12 lex 138 rank {r} base 38 requested 1 active 1' in log
            assert bool(ticket)==(f'H18 written {r} 1' in log)
            if ticket:assert f'H18 load {r} {int(ticket.source!="empty")}' in log
        row=dict(h22=training,tag=tag,idx=idx,arm=self.arm,project=project,sid=sid,audit=self.audit,
                 source=ticket.source if ticket else 'off',changed=bool(ticket and fb!=ticket.initial),
                 prep_ms=1000*prep,finish_ms=1000*(elapsed-(end-start)),ttft_s=tt,visible_s=visible,wall_s=elapsed,
                 prompt=len(prompt),cached=usage['prompt_tokens_details']['cached_tokens'],generated=len(ids),
                 prompt_hash=digest(prompt),id_hash=digest(ids),finish=finish,decode_tps=(len(ids)-1)/nums['decode_s'],**nums)
        if population(self.arm):
            row.update(council.describe(fb))
            for r in (0,1):assert f'H20 size {r} {population(self.arm)}' in log
        msg=dict(role='assistant',content=''.join(content) or None)
        if calls:msg['tool_calls']=[dict(id=f'call_{idx}_{j}',type='function',function=fn) for j,fn in sorted(calls.items())]
        row['action']='+'.join(f['name'] for f in calls.values()) or 'final'
        row['message_hash']=hashlib.sha256(json.dumps(msg,sort_keys=True).encode()).hexdigest()
        (path/'ids.json').write_text(json.dumps(ids))
        with (D/'results'/f'{self.name}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(tag,project,sid,row['source'],row['action'],row['prompt'],row['cached'],len(ids),int(nums['windows']),round(nums['accepted_pct'],2),round(row['decode_tps'],1),row['id_hash'][:9],flush=True)
        return row,msg
