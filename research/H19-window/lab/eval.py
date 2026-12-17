from kl import *
import csv,statistics as st
W=H.parent
tag,k=sys.argv[1:3]
def loadrows(prefix):
 path=W/'results'/(prefix+tag+k)/'results.jsonl'
 return [json.loads(s) for s in path.read_text().splitlines()]
a=loadrows('base');b=loadrows('ab');t=loadrows('trace')
rawrows=a+t+b
archive=list(csv.DictReader(open(W.parent/f'H18-window/data/t{k}.csv')))
arch={i['id_hash'] for i in archive if i['phase']=='live2'}
assert len(a)==3 and len(b)==13 and len(t)==1
assert all(i['image_tokens']==1024 and i['prompt']==int(k)*1024 and i['answer_ok'] for i in rawrows)
print('Control+candidate hashes',[(x['phase'],x['id_hash'][:9]) for x in rawrows], 'archive',list(arch)[0][:9],flush=True)
rows=[{f:r.get(f) for f in ('k','tag','phase','effort','prompt','image_tokens','generated','cached','prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','accepted','drafted','windows','window_ms','id_hash','text_hash','reuse','stopped','mismatch','reasoning')} for r in rawrows]
def save(path,rows):
 with (W/'data'/path).open('w') as f:
    c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
save(f'short-{tag}{k}.csv',rows)
results=[compare(b[-4]['tag'],b[j]['tag']) for j in [-3,-2,-1]]
save(f'kl-{tag}{k}.csv',results)
for item in results:print('KL',item,flush=True)
assert all(i['n']==i['m']==i['positions']==i['common']==i['same_bits'] and not i['bad_argmax'] and not i['max'] for i in results)
assert len({x['id_hash'] for x in rawrows})==1 and len({x['text_hash'] for x in rawrows})==1
assert not a[0]['cached'] and len({i['cached'] for i in rawrows[1:]})==1 and a[1]['cached']>0
for mode in ('live2','dense','live1'):
 v=[i for i in rows[1:] if i['phase']==mode]
 print(k,mode,len(v),'median warm', {f:round(st.median(x[f] for x in v),5) for f in ['prefill_s','ttft_s','visible_s','wall_s','decode_tps','accepted_pct','window_ms']})
print('SAME AS H18 ARCHIVE',arch=={a[0]['id_hash']},flush=True)
if k in ('256','512') and tag=='a':
 import subprocess
 def extra_series(name,phases):
    label=name+tag+k
    subprocess.run([sys.executable,'-B',str(H/'collect.py'),label,k,','.join(f'18:{phase}:fox' for phase in phases)],check=True)
    obs=loadrows(name)
    assert len(obs)==len(phases)
    assert all(all(i[x]==a[1][x] for x in ('prompt','cached','image_tokens','id_hash','text_hash','generated','windows','accepted','drafted')) for i in obs)
    save(label+'.csv',[{x:i.get(x) for x in rows[0]} for i in obs])
 order='AB BA BA AB BA AB AB BA'.replace(' ','')
 extra_series('repeat',['live2' if x=='A' else 'live1' for x in order])
 extra_series('candidate',['live1trace'])
