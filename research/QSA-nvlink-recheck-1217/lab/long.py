"""Fresh cold cache per task. Never change controls or limit a response to fit the budget."""
from requests6 import *
from grade import grade
import time,os
assert Path.cwd().name=='tp2-qnv2-1217'
def write(name,rows):
 with (L/'data'/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
 rows=[];checks=[];scores=[]
 # Alternate slot position across contexts. Prioritize a sample at each context.
 cases=[(512,'guide',330),(256,'scene',365),(512,'print',680),(256,'print',710),(512,'scene',820),(256,'guide',470)]
 for i,(k,t,estimate) in enumerate(cases):
  done=L/f'finished-{k}-{t}'
  saltpath=L/'private'/f'salt-{k}-{t}'
  if not saltpath.exists():
   if time.time()+estimate>float(os.environ['FINISH']):
    print('DEFER',k,t,estimate,flush=True)
    continue
   saltpath.write_text(secrets.token_hex(24))
  salt=saltpath.read_text()
  order=['sbBS','BSsb','bsSB','SBbs','BbsS','sSbB'][i]
  sequence=[('S','cold')]+[(a,'warm') for a in order]+[(a,'audit') for a in 'Ssb']
  group=[]
  for a,w in sequence:
   assert not (L/'ABORT').exists()
   row=run(k,t,a,salt,w)
   group.append(row)
   keep='k task engine phase graph prompt image generated reasoning_tokens cached enabled hit quick encoder_ms repair ttft_s visible_stream prefill_s prefill_tps decode_s decode_tps window_ms accepted proposed accepted_pct windows wall_s finish same_ids same_h14_ids same_text request_sha256 image_sha256 input_sha256 answer_sha256 ids_sha256 start_epoch'.split()
   rows.append({j:row[j] for j in keep})
   write('replica.csv',rows)
  diag=L/'data'/f'audit-{k}-{t}.json'
  if not done.exists():
   tags={a:f'{a}-{k}-{t}-audit' for a in 'Ssb'}
   check=[kl.compare(tags[a],tags[b]) for a,b in [('S','s'),('S','b'),('s','b')]]
   store(diag,check)
   print('KL',k,t,[(d['positions'],d['same_bits'],d['mean']) for d in check],flush=True)
   assert all(d['same_bits']==d['positions']==d['n']==d['m']==d['common']==group[-1]['generated'] and not d['max'] and not d['bad_argmax'] for d in check)
   assert len({tuple(r[f] for f in ('generated','accepted','windows','proposed','ids_sha256','answer_sha256')) for r in group})==1
   assert all(ids(r)==ids(group[0]) for r in group)
   done.touch()
  for a in 'Ssb':
   for j in (0,1):(raw/f'{a}-{k}-{t}-audit'/f'{j}.raw').unlink(missing_ok=True)
  checks+=get(diag);write('replica-kl.csv',checks)
  for a in 'SBsb':
   obj=grade(R/f'{a}-{k}-{t}-warm',t)
   scores.append(dict(k=k,task=t,graph=a,passed=sum(obj.values()),total=len(obj),failed=' '.join(k for k,v in obj.items() if not v)))
  write('quality.csv',scores)
  def avg(a,field):return np.mean([r[field] for r in group if r['phase']=='warm' and r['graph']==a])
  print('REPLICA',k,t,'quality',scores[-1]['passed'],'wall S B s b',*[round(avg(a,'wall_s'),4) for a in 'SBsb'],'window S B s b',*[round(avg(a,'window_ms'),4) for a in 'SBsb'],time.strftime('%T'),flush=True)
 (L/'finished-repeat').touch()
if __name__=='__main__':main()
