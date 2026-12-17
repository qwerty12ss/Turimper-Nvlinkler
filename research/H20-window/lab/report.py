"""Private lab results. Only completed, checked trials are eligible for reporting."""
from pathlib import Path
import os,json,csv,subprocess,sys,statistics as st,hashlib,tarfile,shutil
r=Path(__file__).resolve().parents[1]
d=r/'data'
raw=Path((r/'root').read_text().strip())
storage=r/'private'
storage.mkdir(mode=0o700,exist_ok=True)
events=storage/'events';events.mkdir(mode=0o700,exist_ok=True)
tag=sys.argv[1]
assert tag.isalpha() and raw.parent==Path('/dev/shm') and raw.name.startswith('win20nv.') and raw.resolve()==raw
def read(f):return list(csv.DictReader((d/f).open()))
def write(f,rows):
 if rows:
    with (d/f).open('w') as stream:
        c=csv.DictWriter(stream,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
lengths=['128','256','512']
base=[];pairs=[];kl=[];metrics=[];warnings=[]
for k in lengths:
 q=tag+k
 base.extend(read('summary-'+q+'.csv'));pairs.extend(read('paired-'+q+'.csv'))
 kl.extend(read('kl-'+q+'.csv'))
 p='metrics'+q+'/phases.csv'
 if not (d/p).exists() and (d/('metrics'+q+'/partial/phases.csv')).exists():
    p='metrics'+q+'/partial/phases.csv'
    warnings.append(f'{k}К. Последний контроль вышел за пределы трассы Nsight Systems. Из первых трёх запросов сохранены только фазы, прошедшие исходные проверки покрытия и синхронизации.')
 if (d/p).exists():
    metrics.extend([dict(k=k,**row) for row in read(p) if row['usable']=='True'])
 else:warnings.append('Нет достоверного аппаратного профиля '+k+'К.')
assert len(kl)==9 and all(i['n']==i['m']==i['positions']==i['same_bits'] and not float(i['max']) for i in kl)
write('speed.csv',base);write('paired.csv',pairs);write('kl.csv',kl);write('hardware.csv',metrics)
def fmt(v,n=3):return f'{float(v):.{n}f}'.replace('.',',')
def summarize():
 lines=['# Проверка H18 на NVLink','', 'Физические GPU 3 и 4. A — H18, C — набор H19. E — C с объединённой подготовкой GDN и переносом сложения общего эксперта в W2.' if not (r/f'fallback-{tag}').exists() else 'В первом запуске не удалось захватить дополнительные ядра. A — H18, C и E — два графа одного набора H19 без J1 и K4.', '',
 'На каждой длине 12 блоков из трёх режимов с чередованием порядка. Первые прогревы, профили и проверки логитов исключены из чистого времени. Отрицательная разность соответствует сокращению длительности окна. Интервалы получены повторной выборкой целых блоков на одной задаче.', '',
 '| Ввод | Граф | Окно, мс | К A | Интервал 95% | Побед | Декод, ток/с | TTFT, с | До текста, с | Полный, с | Принятие |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 viable=[]
 for k in lengths:
    for s in ('A','C','E'):
        t=next(i for i in base if i['k']==k and i['arm']==s)
        delta=ci=wins='—'
        if s!='A':
            p=next(i for i in pairs if i['k']==k and i['ref']=='A' and i['variant']==s and i['metric']=='window_ms')
            delta=fmt(p['delta_pct'],2)+'%';ci=f"{fmt(p['lo_pct'],2)} … {fmt(p['hi_pct'],2)}%";wins=p['wins']+'/'+p['n']
        lines.append(f"| {k}К | {s} | {fmt(t['window_ms'])} | {delta} | {ci} | {wins} | {fmt(t['tps'],2)} | {fmt(t['ttft_s'])} | {fmt(t['visible_s'])} | {fmt(t['wall_s'])} | {fmt(t['accepted_pct'],2)}% |")
 for s in ('C','E'):
    g=[x for x in pairs if x['ref']=='A' and x['variant']==s and x['metric']=='window_ms']
    if len(g)==3 and all(float(x['delta_pct'])<=-5 for x in g):viable.append(s)
 lines+=['','Полный словарь 248 320 логитов. Совпали биты на '+str(sum(int(x['positions']) for x in kl))+' сравнениях позиций. KLD равна нулю. Токены совпали с архивом H18, выполнены проверки остановки и попаданий APC.', '']
 for s in [i for i in base if i['arm']=='cold']:
    lines.append(f"* {s['k']}К. Холодный префил H18 {fmt(s['prefill_s'])} с, TTFT {fmt(s['ttft_s'])} с, полный запрос {fmt(s['wall_s'])} с.")
 lines+=['', 'К предварительной цели −5% на всех трёх длинах прошли '+', '.join(viable)+'. Необходима приёмка на шести исторических задачах.' if viable else 'Цель −5% на всех трёх длинах не достигнута. Оснований для перехода к окончательной приёмке по этому критерию нет.', '','[Сводка](data/speed.csv) · [Парные оценки](data/paired.csv) · [Логиты](data/kl.csv) · [Проект](DESIGN.md)']
 if (r/'finished-six').exists():
    six=read('six.csv')
    checks=read('six-kl.csv')
    assert len(six)==30 and len(checks)==6
    def wmean(arm):
        g=[x for x in six if x['phase']=='warm' and x['engine']==arm]
        return sum(float(x['decode_s']) for x in g)*1000/sum(float(x['windows']) for x in g)
    lines=[x.replace('Необходима приёмка на шести исторических задачах.', 'Приёмка на шести задачах выполнена.') for x in lines]
    lines+=['',f"Шесть исторических задач. Среднее окно H18 {fmt(wmean('H18'))} мс, кандидат {fmt(wmean('candidate'))} мс. [Запросы](data/six.csv) · [Логиты](data/six-kl.csv)."]
 if tag=='b' and (r/'ANALYSIS.md').exists():
    lines+=['','[Итог по 624 окнам каждого варианта и ограничения профиля](ANALYSIS.md).']
 if metrics:lines+=['','[Аппаратные счётчики и фазы](data/hardware.csv). Учитываются только строки с достаточным покрытием и точностью синхронизации.']
 if (d/'groups.csv').exists():lines+=['','[Группы ядер](data/groups.csv) · [Совмещение](data/overlap.csv) · [Паузы](data/gaps.csv). Данные профилировщика не использованы в таблице скорости.']
 if (d/'push.csv').exists():lines+=['','[Поранговые интервалы NVLink push](data/push.csv). Задержка от более позднего старта до завершения обоих рангов не равна возможной экономии.']
 lines+=['']+warnings
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n')
 print('preliminary target',viable,flush=True)
summarize()
for x in raw.glob('*-tp*'):
 if x.suffix in ('.events','.tsv','.clk') and x.is_file() and not x.is_symlink():shutil.copyfile(x,events/x.name)
for f in ('profile','groups','push'):
 rc=subprocess.run([sys.executable,'-B',str(r/'lab'/(f+'.py'))],cwd=r)
 if rc.returncode:warnings.append(f'Нужна повторная обработка данных {f}.')
summarize()
if (storage/'numeric.tar.gz').exists():sys.exit(0)
files={}
for row in kl:
 for case in (row['ref'],row['variant']):
    for name in ('ids.json','0.lengths','1.lengths','first.npy','0.raw','1.raw'):
        x=raw/case/name
        assert x.resolve().is_relative_to(raw) and x.is_file()
        files[str(x.relative_to(raw))]=hashlib.sha256(x.read_bytes()).hexdigest()
assert len(files)==72
with tarfile.open(storage/'numeric.part','w:gz',compresslevel=2) as t:
 for name in files:t.add(raw/name,arcname=name,recursive=False)
with tarfile.open(storage/'numeric.part','r:gz') as t:
 assert {i.name:hashlib.sha256(t.extractfile(i).read()).hexdigest() for i in t}==files
(storage/'numeric.part').rename(storage/'numeric.tar.gz')
(storage/'hashes.json').write_text(json.dumps(files,indent=2))
for name in files:
 if name.endswith('.raw'):(raw/name).unlink()
