"""Interleaved HTTP requests with the same public salt and public session ID."""
from client14 import *
import secrets,base64,csv
picture=(E.parent/'weicj-fp8-repeat-tp2-20261211/fox.png').read_bytes()
url='data:image/png;base64,'+base64.b64encode(picture).decode()
salt=secrets.token_hex(24)
ids0=txt0=None
body=dict(model='q4-fp8',messages=[dict(role='user',content=[
    dict(type='text',text='Строка для проверки одинакового входа. '*600),
    dict(type='image_url',image_url=dict(url=url)),
    dict(type='text',text='Назови животное на картинке одним словом.')])],
    temperature=0,top_p=1,seed=7,stream=True,return_token_ids=True,
    stream_options=dict(include_usage=True),reasoning_effort='high',
    chat_template_kwargs=dict(enable_thinking=True),cache_salt=salt,session_id='common-public-id')
rows=[]
trials=[('missing','u','a',0,0),('first_a','u','a',1,0),('again_a','u','a',1,1),
        ('first_b','u','b',1,0),('return_a','u','a',1,1),('other_user','v','a',1,0),
        ('bad_signature','u','a',0,0),('expired','u','a',0,0),('unsigned','u','a',0,0),
        ('return_b','u','b',1,1),('bad_salt','u','a',0,0)]
for i,(label,user,session,on,hit) in enumerate(trials):
    proof=issue(key,user,session,auth,salt if label!='bad_salt' else 'different',body['session_id'],now=time.time()-(200 if label=='expired' else 0))
    if label=='bad_signature':proof=proof[:-1]+('f' if proof[-1]!='f' else 'a')
    pos,g=config('session-'+label,'H14',128)
    hdr={} if label in ('unsigned','missing') else {HEADER:proof}
    tokens=[];prompt=None;usage=None;stop=None
    with s.post(BASE+'/v1/chat/completions',json=body,headers=hdr,stream=True,timeout=(15,None)) as r:
        assert r.ok,r.status_code
        for line in r.iter_lines(chunk_size=65536):
            if not line.startswith(b'data:') or line[5:].strip()==b'[DONE]':continue
            chunk=json.loads(line[5:])
            assert not chunk.get('error')
            if chunk.get('prompt_token_ids'):prompt=chunk['prompt_token_ids']
            if chunk.get('usage'):usage=chunk['usage']
            for v in chunk.get('choices') or []:
                tokens.extend(v.get('token_ids') or [])
                if v.get('finish_reason'):stop=v['finish_reason']
    assert prompt and tokens and usage and stop=='stop'
    m=logs(pos,g)
    if i==0:ids0,txt0=prompt,tokens
    cached=usage['prompt_tokens_details']['cached_tokens']
    row=dict(test=label,enabled=m['enabled'],covered=m['hit'],cached=cached,quick=m['quick'],input_equal=ids0==prompt,output_equal=txt0==tokens,generated=len(tokens))
    rows.append(row)
    print(label,*list(row.values())[1:],flush=True)
    with (L/'sessions.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=row);w.writeheader();w.writerows(rows)
    assert ids0==prompt and txt0==tokens and m['enabled']==on and bool(m['hit'])==bool(hit)
    if on:assert bool(cached)==bool(hit)
print('HTTP OK',flush=True)
(L/'sessions.ok').touch()
