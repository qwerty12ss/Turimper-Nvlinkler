"""Paired cold speed, same-session replay for full-vocabulary KL. No generation limit."""
from client14 import *
import inspect,secrets,shutil,csv,subprocess
import kl
from collections import Counter
import numpy as np
P=E.parent
archive=P/'weicj-fp8-repeat-tp2-20261211'
sys.path[:0]=[str(archive),str(P/'tp2-long-1213')]
import drive as bench
bench.root=archive
src=inspect.getsource(bench.measure)
src=src.replace("req['cache_salt']='dec13-'+out.name+'-'+str(k)","req['cache_salt']=salt")
src=src.replace(' hashes=[]',' hashes=[];generated_ids=[]')
src=src.replace('     hashes.extend(', '     generated_ids.extend(toks)\n     hashes.extend(')
src=src.replace(' wall=time.monotonic()-clock',' wall=time.monotonic()-clock\n (out/"ids.json").write_text(json.dumps(generated_ids))')
src=src.replace(" assert details['cached_tokens']==0 and not d.get('prefix_cache_hits_total') and not d.get('num_preemptions_total')"," assert not d.get('num_preemptions_total')")
assert 'generated_ids.extend' in src and "req['cache_salt']=salt" in src and "assert details[" not in src
exec(src,vars(bench))
R=L/'results'
R.mkdir(exist_ok=True)
def get(p):return json.loads(p.read_bytes())
def store(p,a):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(a,ensure_ascii=False,indent=1)+'\n')
    tmp.replace(p)
def run(k,t,arm,salt,phase):
    tag=f'{arm}-{k}-{t}-{phase}'
    out=R/tag
    done=out/'row.json'
    if done.exists():return get(done)
    assert not out.exists(),f'partial output {tag}'
    out.mkdir(mode=0o700)
    audit=phase!='cold'
    z=raw/tag if audit else None
    if audit:
        assert shutil.disk_usage(raw).free>20*2**30
        z.mkdir(mode=0o700)
    sign=arm=='H14'
    bench.salt=salt
    if sign:s.headers[HEADER]=issue(key,'benchmark',f'{k}.{t}',auth,salt)
    else:s.headers.pop(HEADER,None)
    pos,graph=config(tag,arm,k,z)
    print('START',tag,time.strftime('%T'),flush=True)
    bench.measure(s,BASE,out,k,t,546816)
    m=logs(pos,graph)
    a=get(out/(t+'.json'))
    b=get(archive/f'B{k}_{t}_1'/(t+'.json'))
    assert all(a[u]==b[u] for u in ('request_sha256','image_sha256','input_sha256'))
    assert a['image']==1024 and a['prompt']==k*1024 and a['request_limit'] is None
    assert a['matched_ids'] and a['finish']=='stop' and m['clean'] and m['enabled']==sign
    assert min(m['policy'],m['draft'],m['arm'])>=2,m
    cached=a['usage']['prompt_tokens_details']['cached_tokens']
    if not audit:
        assert not cached and not m['hit']
        if sign:assert min(m['hc'])>0 and min(m['gdn'])>0
    else:
        assert (z/'first.npy').is_file() and all((z/f'{i}.raw').stat().st_size>0 for i in [0,1])
        shutil.copyfile(out/'ids.json',z/'ids.json')
    assert len((out/(t+'.hashes')).read_bytes())==a['generated']*16
    row={u:a[u] for u in ('prompt','image','generated','prefill_s','decode_s','ttft_s','wall_s','reasoning_tokens','prefill_tps','decode_tps','accepted_pct','window_ms','accepted','proposed','windows','finish')}
    if cached:row['prefill_tps']=(row['prompt']-cached)/row['prefill_s']
    row.update(k=k,task=t,engine=arm,phase=phase,cached=cached,**m)
    store(done,row)
    print('DONE',tag,cached,m['hit'],m['quick'],a['generated'],flush=True)
    return row
def ids(r):
    return get(R/('{}-{}-{}-{}'.format(r['engine'],r['k'],r['task'],r['phase']))/'ids.json')
def compare(k,t):
    path=L/f'kl-{k}-{t}.json'
    if path.exists():return
    rows={(arm,ph):get(R/f'{arm}-{k}-{t}-{ph}/row.json') for arm in ('H13','H14') for ph in ('cold','audit')}
    ca,cb=ids(rows['H13','cold']),ids(rows['H14','cold'])
    a,b=ids(rows['H13','audit']),ids(rows['H14','audit'])
    tags=[f'{arm}-{k}-{t}-audit' for arm in ['H13','H14']]
    d=kl.compare(*tags)
    d.update(task=t,k=k,cold_equal=ca==cb,cold_count=len(ca),replay13=ca==a,replay14=cb==b,
             cached13=rows['H13','audit']['cached'],cached14=rows['H14','audit']['cached'])
    store(path,d)
    print('KL',k,t,d['positions'],d['same_bits'],d['mean'],d['cold_equal'],d['replay13'],d['replay14'],flush=True)
    if d['same_bits']==d['positions'] and len(ca)==len(cb)==len(a)==len(b)==d['positions'] and ca==cb==a==b:
        # Keep small summaries, remove only our own reproducible multi-GB scratch.
        for tag in tags:
            for r in (0,1):(raw/tag/f'{r}.raw').unlink()

def main():
    assert (L/'sessions.ok').is_file()
    for i,(k,t) in enumerate((k,t) for k in (256,512) for t in ('guide','print','scene')):
        if (L/f'kl-{k}-{t}.json').exists():continue
        for arm in (('H13','H14') if i%2==0 else ('H14','H13')):
            salt=secrets.token_hex(24)
            for phase in ('cold','audit'):run(k,t,arm,salt,phase)
        compare(k,t)
    (L/'six.done').touch()
if __name__=='__main__':main()
