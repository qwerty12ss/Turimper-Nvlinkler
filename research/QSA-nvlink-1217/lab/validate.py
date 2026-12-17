"""Cross-check the archival identifiers and all visible outputs without publishing text."""
from aggregate import *
import struct
def digest(ids):return hashlib.sha256(json.dumps(ids).encode()).hexdigest()
def nrepeat(ids,n):
 # Max count of adjacent equal n-token spans anywhere, including before the final visible answer.
 top=1
 for i in range(len(ids)-2*n+1):
  if ids[i]!=ids[i+n]:continue
  j=i+n
  while j+n<=len(ids) and ids[j:j+n]==ids[i:i+n]:j+=n
  top=max(top,(j-i)//n)
 return top
def run():
 rows=[]
 for d,sess in [(A,'A'),(B,'B')]:
  data=d/'data'
  cases=load(data/('six.csv' if d==A else 'replica.csv'))
  raw=Path((d/'root').read_text().strip())/'long'
  if (d/'private/long').is_dir():raw=d/'private/long'
  for (k,t) in itertools.product((256,512),('guide','print','scene')):
   group=[x for x in cases if x['task']==t and int(x['k'])==k]
   if not group:continue
   ids=json.loads((d.parent/'H15-audit/results'/f'H15-{k}-{t}-warm'/'ids.json').read_text())
   assert all(int(x['generated'])==len(ids) and x['ids_sha256']==digest(ids) and x['same_ids']==x['same_text']==x['same_h14_ids']=='True' for x in group)
   for x in group:
    path=raw/f"{x['graph']}-{k}-{t}-{x['phase']}"
    assert json.loads((path/'ids.json').read_text())==ids
    assert (path/f'{t}.txt').read_bytes()==(d.parent/'H14-accept/results'/f'H14-{k}-{t}-warm'/f'{t}.txt').read_bytes()
   rows.append(dict(session=sess,k=k,job=t,all_requests=len(group),matched=len(group),stop=sum(x['finish']=='stop' for x in group),tokens=len(ids),**{'max_repeats_'+str(n):nrepeat(ids,n) for n in (16,32,64,128)}))
 save('repetition',rows)
 print(rows[-1])
if __name__=='__main__':run()
