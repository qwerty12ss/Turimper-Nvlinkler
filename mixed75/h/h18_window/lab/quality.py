from pathlib import Path
import collections,csv,hashlib,json,os
u=Path(os.environ['U']); r=Path((u/'root').read_text().strip())/'final';h=Path(os.environ['L'])
rows=[]
for d in sorted(r.glob('Win-*-warm')):
    _,k,t,_=d.name.split('-')
    text=(d/(t+'.txt')).read_bytes()
    ids=json.loads((d/'ids.json').read_text())
    obj=json.loads(text)
    assert isinstance(obj,dict)
    field={'guide':'narration','print':'source_ppi','scene':'js'}[t]
    assert obj[field]
    for folder in (d,r/f'Win-{k}-{t}-cold',r/f'H15-{k}-{t}-warm',h/'results'/f'H15-{k}-{t}-warm'):
        assert (folder/(t+'.txt')).read_bytes()==text and json.loads((folder/'ids.json').read_text())==ids
    top=collections.Counter(tuple(ids[i:i+48]) for i in range(len(ids)-47)).most_common(1)[0][1]
    loop=any(ids[i:i+48]==ids[i+48:i+96]==ids[i+96:i+144] for i in range(len(ids)-143))
    assert not loop
    rows.append(dict(k=k,task=t,tokens=len(ids),json_fields=len(obj),required=field,answer_sha256=hashlib.sha256(text).hexdigest(),identical=True,max_48gram_count=top,triple_block=loop))
assert len(rows)==6
with (u/'data/quality.csv').open('w') as f:
    c=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');c.writeheader();c.writerows(rows)
