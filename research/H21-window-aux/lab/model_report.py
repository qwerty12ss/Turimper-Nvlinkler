from pathlib import Path
import csv
d=Path(__file__).resolve().parents[1]
def read(what,k):return list(csv.DictReader(open(d/'data'/f'{what}-c{k}.csv')))
lines=['# Контроль на резервной паре GPU 1 и 2','', 'A — H18, C — лучший вариант H20, E — C с изменённым keep8. Исходный размер LRU сохранён. Все используют NCCL SHM. Для оценки вклада нового ядра сопоставлять E с C. Интервалы показывают разброс на одном коротком задании при шести перестановках. Эти числа не переносятся на NVLink.','','| Ввод | A мс | C мс | E мс | E к C | Интервал 95% | E к A | Совпадений позиций |','|---|---:|---:|---:|---:|---:|---:|---:|']
for k in (128,256,512):
 rows=read('summary',k);pair=read('paired',k);kl=read('kl',k)
 assert len(kl)==3 and all(i['n']==i['m']==i['same_bits']==i['positions'] and not float(i['max']) for i in kl)
 def pct(a):return next(r for r in pair if r['metric']=='window_ms' and r['ref']==a and r['variant']=='E')
 v=[float(next(i['window_ms'] for i in rows if i['arm']==s)) for s in 'ACE']
 f=pct('C')
 lines.append(f"| {k}К | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {float(f['delta_pct']):+.2f}% | {float(f['lo_pct']):+.2f} … {float(f['hi_pct']):+.2f}% | {float(pct('A')['delta_pct']):+.2f}% | {sum(int(i['positions']) for i in kl)} |".replace('.',','))
lines+=['','Проверки общего префикса, полного словаря 248 320 логитов и повторяемости пройдены. KLD равна нулю. Проверены остановка, кэширование и хеши токенов H18. Аппаратное расширение LRU в серию не входило.']
(d/'MODEL.md').write_text('\n'.join(lines)+'\n')
