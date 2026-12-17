from pathlib import Path
import json,csv,hashlib,statistics
root=Path(__file__).parent
d=root/'data'
def write(name,items):
    with (d/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0],lineterminator='\n');w.writeheader();w.writerows(items)
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
tasks={'guide':'Аудиогид','print':'Типография','scene':'Three.js'}
keys='k task phase prompt image cached generated reasoning_tokens prefill_s prefill_tps ttft_s visible_stream decode_s decode_tps wall_s accepted proposed accepted_pct windows window_ms finish'.split()
rows=[];cases=[]
for k in (256,512):
 for t in tasks:
  for phase in ('cold','warm'):
   res=[]
   for name,folder in [('H15',root.parent/'H15-audit/results'/f'H15-{k}-{t}-{phase}'),('H25',root/'results'/f'H18-{k}-{t}-{phase}')]:
    a=get(folder/'row.json')
    assert a['finish']=='stop' and a['clean'] and a['prompt']==k*1024 and a['image']==1024
    row=dict(build=name,**{q:a[q] for q in keys},text_sha256=sha(folder/f'{t}.txt'),ids_sha256=sha(folder/'ids.json'),stream_sha256=sha(folder/f'{t}.hashes'))
    rows.append(row);res.append(row)
   a,b=res
   assert all(a[u]==b[u] for u in ['text_sha256','ids_sha256','stream_sha256','cached','generated','prompt','image'])
   cases.append(dict(k=k,task=t,phase=phase,generated=b['generated'],baseline_s=a['wall_s'],wall_s=b['wall_s'],saved_s=a['wall_s']-b['wall_s'],time_reduction_pct=100*(1-b['wall_s']/a['wall_s']),ttft_s=b['ttft_s'],first_text_s=b['visible_stream'],prefill_s=b['prefill_s'],baseline_tps=a['decode_tps'],decode_tps=b['decode_tps'],gain_pct=100*(b['decode_tps']/a['decode_tps']-1)))
write('measurements.csv',rows);write('comparisons.csv',cases)
summary=[]
for phase in ('cold','warm'):
 for k in (256,512,'all'):
  for build in ('H15','H25'):
   group=[r for r in rows if r['build']==build and r['phase']==phase and (k=='all' or r['k']==k)]
   total=lambda key:sum(r[key] for r in group)
   n=len(group)
   summary.append(dict(phase=phase,k=k,build=build,cases=n,wall_s=total('wall_s'),prefill_s=total('prefill_s'),ttft_avg=total('ttft_s')/n,visible_avg=total('visible_stream')/n,decode_s=total('decode_s'),generated=total('generated'),decode_tps=(total('generated')-n)/total('decode_s'),accept_pct=100*total('accepted')/total('proposed'),windows=total('windows'),window_ms=1000*total('decode_s')/total('windows')))
write('summary.csv',summary)
for r in summary:
 if r['k']=='all':print(r)
h19=[r for r in csv.DictReader((root.parent/'H19-draft/data/six.csv').open()) if r['engine']=='H19' and r['phase'] in ('cold','warm')]
assert len(h19)==12
diffs=[]
for a in h19:
 b=next(r for r in rows if r['build']=='H25' and all(str(r[k])==a[k] for k in ('phase','task','k')))
 assert all(float(a[k])==b[k] for k in ('generated','prompt','cached'))
 diffs.append(dict(k=a['k'],task=a['task'],phase=a['phase'],**{build+'_'+k:float(row[k]) for build,row in [('H19',a),('H25',b)] for k in ('wall_s','prefill_s','decode_s','decode_tps','windows','window_ms','ttft_s','generated')}))
write('vs-H19.csv',diffs)
for phase in ('cold','warm'):
 group=[r for r in diffs if r['phase']==phase]
 for build in ('H19','H25'):
  total=lambda k:sum(r[build+'_'+k] for r in group)
  print(phase,build,'total',total('wall_s'),'pp',total('prefill_s'),'tps',(total('generated')-len(group))/total('decode_s'),'windows',total('windows'))
