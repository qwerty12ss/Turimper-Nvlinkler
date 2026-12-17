import json,csv,pathlib as pl,sys
def load(path):return [json.loads(x) for x in pl.Path(path+'/results.jsonl').read_text().splitlines()]
with open('data/requests.csv','w') as f:
 out=csv.writer(f)
 fields='k prompt image_tokens cached generated recorded_windows accepted drafted accepted_pct prefill_s ttft_s visible_s decode_tps window_ms wall_s answer_ok mismatch id_hash'.split()
 out.writerow(fields+['ids_H19','text_H19','repeat'])
 for k in (128,256,512):
  x=load(f'results/reala{k}');ref=load(f'../H19-window/results/basea{k}')
  assert len(x)==2
  for i,t in enumerate(x):
   row=[t[u] for u in fields]+[t['id_hash']==ref[i]['id_hash'],t['text_hash']==ref[i]['text_hash'],t['id_hash']==x[0]['id_hash']]
   print(*row);out.writerow(row)
