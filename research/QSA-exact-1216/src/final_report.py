from pathlib import Path
import csv,re,json
def read(n):
 return list(csv.DictReader(open(f'data/{n}.csv')))
def val(z,metric='window_ms',**kw):
 x,=[v for v in z if v['metric']==metric and all(v[a]==str(b) for a,b in kw.items())]
 return float(x.get('delta_pct',x.get('pct',x.get('avg_pct'))))
def fmt(x):return (f'{x:+.2f}%').replace('.',',').replace('-','−')
a,b,c=map(read,['paired','tri','crossover'])
lines=['| Длина | Сначала H19 | Сначала B4 | Окно, равный вес запусков | Полный запрос, равный вес |','|---|---:|---:|---:|---:|']
for k in (64,128,255,256,512):
 u=fmt(val(b,k=k,ref='live2',candidate='live1'))
 if k==255:
  lines.append(f'| 255К | — | {u} | — | — |');continue
 lines.append(f"| {k}К | {fmt(val(a,k=k))} | {u} | {fmt(val(c,k=k))} | {fmt(val(c,'wall_s',k=k))} |")
x=sum((read(n) for n in ('accuracy','accuracy-b','fullkla256','fullkla512')),[])
assert all(v['n']==v['common']==v['positions']==v['same_bits'] and not float(v['max']) and int(v['changed_logits'])==int(v['bad_argmax'])==0 for v in x)
n=sum(int(v['n']) for v in x)
rows=read('requests')+read('extra')+read('requests-b')
for k in (64,128,255,256,512):
 g=[y for y in rows if int(y['k'])==k]
 assert all(len({v[j] for v in g})==1 for j in ('id_hash','windows','generated','accepted','drafted'))
 assert all(v['answer_ok']=='True' and not int(v['mismatch']) for v in g)
cold=json.loads(Path('results/basea255/results.jsonl').read_text().splitlines()[0])
assert cold['image_tokens']==1024 and cold['answer_ok'] and cold['id_hash']==next(y['id_hash'] for y in rows if int(y['k'])==255)
print('requests',len(rows)+1,'logit checks',len(x),n,'values',n*248320)
quality=f"В {len(x)} сравнениях сверено {n} позиций с учётом повторов. В каждой позиции сопоставлены все 248320 логитов на одном и том же префиксе. Побитовых отличий нет, KLD равна нулю. На каждой длине совпали выходные токены, число окон и принятие DFlash2. Проверка правильности ответа на изображение пройдена. Эталон первой серии — qsa12 на запасной паре, второй — H19 на той же паре. Для 255К с первым запуском дополнительно сверены токены холодного ответа, полный аудит этой длины проведён во втором запуске."
p=Path('README.md');s=p.read_text()
p.write_text(s.replace('@TABLE@','\n'.join(lines)).replace('@QUALITY@',quality))
assert not re.search('@[A-Z]+@',p.read_text())
for path in re.findall(r'\]\(([^)]+)\)',p.read_text()):assert Path(path).exists(),path
print(*lines,sep='\n')
