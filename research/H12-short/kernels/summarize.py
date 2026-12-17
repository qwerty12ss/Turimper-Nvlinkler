"""Produce a local report from signed microbenchmarks. No model or GPU initialisation."""
import csv,statistics as st,hashlib
from pathlib import Path
h=Path(__file__).parent.resolve()
catalog={
    'sum':('H11K','1 слой'),
    'mem':('H11K','1 слой'),
    'cross':('H11K','38 слоёв'),
    'out':('маска + кэш','38 слоёв'),
    'rate':('маска + кэш','38 слоёв'),
    'opt':('H11K top8 + маска','1 слой'),
    'narrow':('маска + 111 + W2 6','38 слоёв'),
    'merge':('маска + 111 + W2 6','38 слоёв'),
    'recheck':('маска + merge100 + W2 6','38 слоёв'),
    'combine':('маска + merge100 + W2 6','38 слоёв'),
    'shape':('маска + merge100 + W2 6','38 слоёв'),
    'pairmix':('маска + 100/41610','38 слоёв'),
    'stride13':('маска + 100/41610','38 слоёв'),
    'words':('R5 с LRU от top8 до суммы','38 слоёв'),
    'stripes':('Победитель PRMT либо R5','38 слоёв'),
    'active13':('Выбранная W13 после PRMT и stripes','38 слоёв'),
    'bank2':('Выбранная W2 после active13','38 слоёв'),
    'keep8':('838 + remap и fill','38 слоёв')}

body=['# Результаты коротких сравнений MoE','',
'Парные итоги CUDA Events в микросекундах. Плюс в столбце экономии означает ускорение. В колонках времени приведены отдельные медианы. Экономия — медиана попарных разностей. Разность двух медиан может дать другое число. Победа засчитывается по средним двум повторам каждой стороны в одном блоке ABBA или BAAB. Два ранга с одной парой карт — связанные наблюдения. Доля побед показывает повторяемость на этом стенде, это не вероятность успеха на новой задаче.','',
'В таблице только кандидаты, дошедшие до повторной серии. Исходные данные каждого этапа доступны по ссылке. Подпись SHA фиксирует версии файлов при замере. Её проверка не заменяет проверку корректности алгоритма.','',
'| Этап | Контроль | Объём | Вариант | Контроль, мкс | Опыт, мкс | Экономия, мкс | Минимум | Победы |',
'|---|---|---|---|---:|---:|---:|---:|---:|---:|']
rank=[]
def num(x,sgn=False):
    return (f'{x:+.3f}' if sgn else f'{x:.3f}').replace('.',',')
for stage,(ref,scope) in catalog.items():
    d=h/(stage+'-results')
    if not (d/'pass.sha256').exists():continue
    for line in (d/'pass.sha256').read_text().splitlines():
        sig,name=line.split()
        assert (h/name).resolve().is_relative_to(h)
        assert sig==hashlib.sha256((h/name).read_bytes()).hexdigest(),(stage,name)
    with (d/'summary.csv').open() as f:z=[r for r in csv.DictReader(f) if r['stage']=='verify' and (stage!='keep8' or r['op']=='sequence')]
    for name in sorted(set(r['variant'] for r in z)):
        data=[r for r in z if r['variant']==name]
        assert len(data)==(6 if scope=='1 слой' else 24 if stage in ('words','stripes','active13','bank2') else 12 if stage=='keep8' else 18)
        med=lambda k,items=data:st.median(float(y[k]) for y in items)
        saving=med('saved_us');floor=min(float(t['saved_us']) for t in data)
        wins=sum(int(t['wins']) for t in data);pairs=sum(int(t['rounds']) for t in data)
        body.append(f"| [{stage}]({stage}-results/summary.csv) | {ref} | {scope} | `{name}` | {num(med('base_us'))} | {num(med('candidate_us'))} | {num(saving,True)} | {num(floor,True)} | {wins}/{pairs} |")
        if (stage,name) in (('cross','both'),('opt','fused_838'),('rate','free_share_s1'),('merge','m0_l0_f0_free'),('combine','n16_w16_s1_p0'),('pairmix','pack1_skip1_u8_cache2')) or stage in ('keep8','words','stripes','active13','bank2'):
            t=[]
            for tag in ('128','256','512'):
                for gpu in ('3','4'):
                    subset=[r for r in data if r['k'].startswith(tag) and r['gpu']==gpu]
                    t.append(num(med('saved_us',subset),True))
            rank.append('| '+stage+' '+name+' | '+scope+' | '+' | '.join(t)+' |')
body.extend(['','## По происхождению входов','',
'Медианная экономия в мкс. Числа 128, 256 и 512 обозначают архивные прогоны, из которых взяты трассы или признаки. Новые длинные запросы здесь не выполнялись. У top8 измеряется только выбор и подготовка плана на один слой. У keep8 измеряется только выбор и перенос через LRU, 24 окна подряд с нормировкой на одно из них. У words, stripes, active13 и bank2 включена цепочка от выбора top8 до суммы. В остальных строках замерены 38 слоёв от подготовки плана до суммы.','',
'| Вариант | Объём | 128 GPU3 | 128 GPU4 | 256 GPU3 | 256 GPU4 | 512 GPU3 | 512 GPU4 |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|',*rank,'',
'По каждому этапу брали свой контроль. Складывать коэффициенты ускорения или выдавать сумму экономии за замер целого окна нельзя. Подробности приведены в [описании](README.md) и [плане](PLAN.md).',''])
d=h/'keep8-results'
if (d/'pass.sha256').exists():
    body.extend(['','## Промахи LRU','',
       'Здесь приведены медианные разницы на 38 слоях в мкс. Крупный промах выбран из архивных данных по наибольшему числу обращений к отсутствующим экспертам после нулевого окна. В последовательности показаны два независимых фрагмента на длину по 24 окна с исходными переходами между состояниями. Время в обоих графах включает восстановление 320 КиБ метаданных один раз на фрагмент.','',
       '| Режим | Отдельный fill | Старт | Попадания | Один промах | Несколько промахов | Пик 24 | Последовательность |',
       '|---|---|---:|---:|---:|---:|---:|---:|'])
    z=list(csv.DictReader(open(d/'summary.csv')))
    for key in sorted({r['variant'] for r in z}):
        x=['да' if key in ('keep1','keep2') else 'нет']
        for op in ('cold','hit','one','heavy','peak','sequence'):
            vals=[float(r['saved_us']) for r in z if r['variant']==key and r['op']==op]
            x.append(num(st.median(vals),True) if vals else '—')
        body.append('| '+key+' | '+' | '.join(x)+' |')
    body.append('')
from slot5_report import slot5
body[2:2]=slot5(h,num)
from gate_report import gate_report
gate_report(body,h,num)
(h/'RESULTS.md').write_text('\n'.join(body))
print(len(body),'lines')
