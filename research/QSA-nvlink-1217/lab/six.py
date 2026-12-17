"""One priming run, four clean runs and separate same-prefix logit checks on each official input."""
from requests6 import *
from grade import grade
import time,os
assert Path.cwd().name=='tp2-qnv-1217'
def write(name,rows):
 with (L/'data'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
 rows=[];checks=[];scores=[]
 for i,(k,t) in enumerate([(k,t) for k in (256,512) for t in ('guide','print','scene')]):
  done=L/f'finished-{k}-{t}'
  saltpath=L/'private'/f'salt-{k}-{t}'
  if not saltpath.exists():saltpath.write_text(secrets.token_hex(24))
  salt=saltpath.read_text()
  order=['BSsb','SBbs','bsSB','sbBS','BSsb','SBbs'][i]
  sequence=[('S','cold')]+[(a,'warm') for a in order]+[(a,'audit') for a in ('SBVU' if i%2==0 else 'BSUV')]+[(a,'warm') for a in ('UV' if i%2==0 else 'VU')]
  # Measure both warm controls before creating multi-GB audit files on NUMA 1.
  if i>0:
   sequence=[(a,w) for a,w in sequence if w!='audit']+[(a,'audit') for a in ('VUSB' if i%2==0 else 'VUBS')]

  group=[]
  for a,w in sequence:
   assert not (L/'ABORT').exists()
   row=run(k,t,a,salt,w)
   if i>0 and w=='audit' and a=='U' and not done.exists():
    # The V -> U result is final before starting either of the H19 audits.
    p=L/'data'/f'prior-{k}-{t}.json'
    if not p.exists():
     early=kl.compare(f'V-{k}-{t}-audit',f'U-{k}-{t}-audit')
     assert early['positions']==early['same_bits']==early['common']==early['n']==early['m'] and not early['bad_argmax']
     store(p,early)
    for j in (0,1):(raw/f'U-{k}-{t}-audit'/f'{j}.raw').unlink(missing_ok=True)

   group.append(row)
   keep='k task engine phase graph prompt image generated reasoning_tokens cached enabled hit quick encoder_ms repair ttft_s visible_stream prefill_s prefill_tps decode_s decode_tps window_ms accepted proposed accepted_pct windows wall_s finish same_ids same_h14_ids same_text request_sha256 image_sha256 input_sha256 answer_sha256 ids_sha256 start_epoch'.split()
   rows.append({j:row[j] for j in keep})
   write('six.csv',rows)
  diag=L/'data'/f'audit-{k}-{t}.json'
  if not done.exists():
   tags={a:f'{a}-{k}-{t}-audit' for a in 'SBVU'}
   check=[kl.compare(tags[a],tags[b]) for a,b in [('S','B'),('V','S'),('V','B')]]
   check.append(get(L/'data'/f'prior-{k}-{t}.json') if i else kl.compare(tags['V'],tags['U']))
   store(diag,check)
   print('KL',k,t,[(d['positions'],d['same_bits'],d['mean']) for d in check],flush=True)
   assert all(d['same_bits']==d['positions']==d['n']==d['m']==d['common']==group[-1]['generated'] and not d['max'] and not d['bad_argmax'] for d in check)
   assert len({tuple(r[f] for f in ('generated','accepted','windows','proposed','ids_sha256','answer_sha256')) for r in group})==1
   assert all(ids(r)==ids(group[0]) for r in group)
   done.touch()
  for a in 'SBVU':
   for j in (0,1):(raw/f'{a}-{k}-{t}-audit'/f'{j}.raw').unlink(missing_ok=True)
  checks+=get(diag);write('six-kl.csv',checks)
  for a in 'SBsbUV':
   obj=grade(R/f'{a}-{k}-{t}-warm',t)
   scores.append(dict(k=k,task=t,graph=a,passed=sum(obj.values()),total=len(obj),failed=' '.join(k for k,v in obj.items() if not v)))
  write('quality.csv',scores)
  def avg(a,field):return np.mean([r[field] for r in group if r['phase']=='warm' and r['graph'].upper()==a])
  print('SIX',k,t,'quality',scores[-1]['passed'],'wall S B',*[round(avg(a,'wall_s'),4) for a in 'SB'],'window S B',*[round(avg(a,'window_ms'),4) for a in 'SB'],time.strftime('%T'),flush=True)
 (L/'finished-six').touch()
if __name__=='__main__':main()
