"""Simulate server-side events in memory. No sockets or GPU."""
from types import SimpleNamespace
import json
import client as C
assert C.parse('vllm:request_success_total{model_name="q4",finished_reason="abort"} 1.0\n')['finished_abort']==1
class Session:
    status_code=200
    def get(self,*a,**kw): raise AssertionError("network forbidden")
    def post(self,url,**kw):
        assert url==C.BASE+'/v1/chat/completions' and not kw['allow_redirects']
        packet=json.loads(kw['data'])
        assert not any(name in packet for name in ('max_tokens','max_completion_tokens','reasoning_budget'))
        assert packet['cache_salt']==str(c.salt)
        return self
    def __enter__(self):
        return self
    def __exit__(self,*args):pass
    def iter_lines(self,**kw):
        yield b'data: '+json.dumps(dict(prompt_token_ids=ids)).encode()
        text='1337' if c.images[-1]=='I' else 'Лиса'
        yield b'data: '+json.dumps(dict(choices=[dict(token_ids=[1,2],delta=dict(content=text))])).encode()
        assert not c.cancel
        yield b'data: '+json.dumps(dict(choices=[dict(finish_reason='stop')],usage=dict(
            prompt_tokens=len(ids),completion_tokens=2,
            prompt_tokens_details=dict(cached_tokens=hits,multimodal_tokens=dict(image=1024*len(c.images)))))).encode()
        yield b'data: [DONE]'
C.flags=lambda:0
C.verify=lambda offset: {'flags_verified':True}
C.metrics=lambda sess:dict(num_requests_waiting=0,num_requests_running=0)
C.complete=lambda session,before,cancel:({},dict(request_prefill_time_seconds_count=1,request_prefill_time_seconds_sum=2,finished_abort=int(cancel)))
data=C.Data()
history=[]
seen={}
for c in C.cases(True):
    ids,_=data.render(c)
    lim=max([0]+[C.match(prev,(c,ids),data.img) for prev in history])
    hits=min(lim,129024)//4608*4608
    row=C.run_case(Session(),data,c,str(c.salt),history,seen)
    assert row['prompt_ids_equal']
    if c.cancel:
        assert row['abort_observed'] and row['closed_early']
    else:
        assert row['cache_safe'] and row['usage_ok'] and row['answer_ok'] and row['isolation_ok'] is not False
        assert row.get('all_output_ids_match_first') is not False
    s=json.dumps(row)
    for disallowed in ('base64','"1337"','Лиса','Bearer','cache_salt','token_ids','image_url'):
        assert disallowed not in s
print('OK 11 simulated streams, salts, image boundaries, effort, close and retry, aggregate output')
