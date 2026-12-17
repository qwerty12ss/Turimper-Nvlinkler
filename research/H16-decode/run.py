import sys,os
from pathlib import Path
sys.path.insert(0,os.getenv('L'))
from six15 import *
D=Path(os.environ['D'])
root=Path((D/'root').read_text().strip())
def collect(k,t):
    tag=f'T16-{k}-{t}'
    out=root/tag
    out.mkdir(mode=0o700)
    salt=secrets.token_hex(24)
    s.headers[HEADER]=issue(key,'benchmark',f'{k}.{t}',auth,salt)
    bench.salt=salt
    pos,g=config(tag,'H15',k)
    put('mode13',json.dumps(dict(get(E/'mode13'),trace16=str(out))))
    print('start',tag,time.strftime('%T'))
    bench.measure(s,BASE,out,k,t,546816)
    meta=logs(pos,g)
    a=get(out/(t+'.json'))
    b=get(R/f'H15-{k}-{t}-warm'/'ids.json')
    assert a['image']==1024 and a['prompt']==k*1024 and a['request_limit'] is None
    assert a['matched_ids'] and a['finish']=='stop' and meta['clean'] and min(meta['policy'],meta['draft'],meta['arm'])>=2
    assert b==get(out/'ids.json')
    x,y=[np.load(out/f'r{i}.npz') for i in [0,1]]
    print('done',tag,len(b),a['windows'],len(x['count']),x['count'].sum(),{u:np.sum(x[u]!=y[u]).item() for u in x.files},time.strftime('%T'))
    gold=np.fromfile(raw/f'H15-{k}-{t}-audit/0.lengths',np.uint8)
    assert np.array_equal(gold,x['count'][:,0])
    assert np.array_equal(x['experts'],y['experts'])
    (out/'valid').touch()
for j in sys.argv[1:]:
    k,t=j.split('-')
    collect(int(k),t)
