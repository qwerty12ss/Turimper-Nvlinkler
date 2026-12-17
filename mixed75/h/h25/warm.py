from pathlib import Path
import csv,json,os
F=Path.cwd()
P=Path(os.environ['P'])
vocab=json.loads((Path.home()/'.local/share/ai-models/Qwen4-35B-A3B-FP8/tokenizer-compat/vocab.json').read_text())
inv={n:k for k,n in vocab.items()}
rr=[]
for folder in sorted((F/'results').glob('*warm')):
 _,k,t,_=folder.name.split('-')
 first=json.loads((folder/'ids.json').read_text())[0]
 assert first in inv and first in (9764,19582,19736)
 for name,base in [('H10',P/'tp2-H10-combo-1215/results/H10'/f'{k}-{t}'/'audit3'),('H15',F.parent/'H15-audit/results'/f'H15-{k}-{t}-warm'),('H25',folder)]:
  j=json.loads((base/(t+'.json')).read_text())
  cached=j['usage']['prompt_tokens_details']['cached_tokens']
  assert j['reasoning_seen'] and j['reasoning_tokens']>0 and j['ttft_s']<j['visible_stream']
  assert cached=={'256':260352,'512':523008}[k] and (base/(t+'.hashes')).read_bytes()==(folder/(t+'.hashes')).read_bytes()
  rr.append([name,k,t,cached,first,j['ttft_s'],j['prefill_s'],name=='H10'])
 for name in ('H19','H20'):
  a=[r for r in csv.DictReader(open('../'+name+'-draft/data/six.csv')) if (r['engine'],r['k'],r['task'],r['phase'])==(name,k,t,'warm')]
  assert len(a)==1
  r=a[0]
  assert int(r['cached'])==cached and int(r['reasoning_tokens'])==j['reasoning_tokens'] and int(r['generated'])==j['generated']
  rr.append([name,k,t,cached,first,r['ttft_s'],r['prefill_s'],False])
with open('data/ttft-warm.csv','w') as f:
 w=csv.writer(f);w.writerow(['build','k','task','cached','first_id','ttft_s','prefill_s','audit']);w.writerows(rr)
