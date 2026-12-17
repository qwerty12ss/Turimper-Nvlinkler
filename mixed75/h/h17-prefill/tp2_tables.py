"""Generate Russian numerical tables from approved numerical fields only."""
import csv,statistics as st,math,ast
from pathlib import Path
assert __debug__
root=Path(__file__).parent
def read(name):return list(csv.DictReader((root/name).open()))
def per(rows,k):return [r for r in rows if int(r['k'])==k]
def fmt(x,d=3):return f'{float(x):.{d}f}'.replace('.',',')
def gain(x,y):return f'{100*(x/y-1):+.2f}%'.replace('.',',')
def table(head,body):
    return '| '+' | '.join(head)+' |\n|:--|'+'--:|'*(len(head)-1)+'\n'+'\n'.join('| '+' | '.join(map(str,row))+' |' for row in body)+'\n'
def pair(a,b,d=3):return fmt(a,d)+' → '+fmt(b,d)
def change(g,key,d=3):
    return pair(*(st.median(float(r[key]) for r in z) for z in g),d)
def group(rows):return [[r for r in rows if r['mode']==m] for m in '03']
def report():
    sizes=(128,256,512)
    data=read('tp2_times.csv');warm=read('tp2_warm.csv')
    clean=[r for r in data if r['tag'].startswith('clean') and not int(r['cached'])]
    def cold(k):return [next(r for r in per(clean,k) if int(r['pp_mode'])==m) for m in [0,3]]
    def times(k,key):return [float(r[key]) for r in cold(k)]
    t0,t1=[sum(v) for v in zip(*(times(k,'prefill_s') for k in sizes))]
    w0,w1=[sum(v) for v in zip(*(times(k,'wall_s') for k in sizes))]
    print('Totals',t0,t1,gain(t0,t1),w0,w1,gain(w0,w1))
    s=['# TP2 с изображением. Результаты H17 и B8+C4',
       '16 декабря 2026 г. Изолированная пара RTX 2080 Ti 22 ГиБ, NVLink NV2, лимит 220 Вт, NUMA 1. Qwen4‑35B‑A3B FP8, два ранга, DFlash2 K7 с H17 variant17=3. Одна активная последовательность. Короткая проверка fox в режиме High, ровно одно изображение на 1024 токена. В таблицах стрелка направлена от H17 к кандидату.',
       '## Префил при пустом кэше']
    body=[];ends=[]
    for k in sizes:
        a,b=times(k,'prefill_s');n=k*1024
        body.append([f'{k}К',pair(a,b),pair(n/a,n/b,0),gain(a,b),fmt(a/1.07),fmt(a/1.07-b)])
        ends.append([f'{k}К',*[pair(*times(k,key)) for key in ['ttft_s','visible_s','wall_s']],fmt(times(k,'wall_s')[0]-times(k,'wall_s')[1])])
    s.append(table(['Вход','Префил, с','Ток/с','Прирост','Цель, с','Запас, с'],body))
    s.append(f'Суммарно 917 504 входных токена за {pair(t0,t1)} с. Скорость по отношению сумм {gain(t0,t1)}. Уменьшение времени {fmt(t0-t1)} с, или {fmt(100*(1-t1/t0),2)}%. Цель соответствует T / 1,07. Отрицательный запас показывает, сколько секунд ещё требуется убрать. В сумме больший вес имеют длинные запросы.')
    s+=['## Первый токен, видимый текст и полное время без кэша',table(['Вход','TTFT, с','Видимый текст, с','Wall, с','Экономия, с'],ends),
        f'Полное время трёх запросов {pair(w0,w1)} с. Экономия {fmt(w0-w1)} с ({fmt(100*(1-w1/w0),2)}%). Одна чистая холодная пара на длину. Сначала отдельный прогрев 128К с B8+C4, занявший 19,440 с префила. Он сохранён отдельно от основных пар. На 128К и 512К первым шёл H17, на 256К первым шёл кандидат. Использовалась изоляция сессий кэша. Профилирование и запись логитов выключены.',
        '## Горячий APC и декод']
    rows=[];dec=[];med=[]
    for k in sizes:
        obs=per(warm,k);g=group(obs)
        assert [len(z) for z in g]==[6,6]
        delta=st.median((float(b['ttft_s'])-float(a['ttft_s']))*1000 for a,b in zip(*g))
        rows.append([f'{k}К',int(obs[0]['cached']),*[change(g,key) for key in ('prefill_s','ttft_s','visible_s','wall_s')],fmt(delta,1)])
        dec.append([f'{k}К',obs[0]['generated'],change(g,'decode_tps',2),change(g,'window_ms',3),change(g,'accepted_pct',2),change(g,'windows',0)])
        raw=[r for r in per(data,k) if r['tag'].startswith('clean') and int(r['cached'])]
        rawg=[[r for r in raw if int(r['pp_mode'])==m] for m in (0,3)]
        med.append([f'{k}К',change(rawg,'ttft_s'),change(rawg,'wall_s'),change(rawg,'decode_tps',2)])
    s+=['Сначала два повтора сразу после каждого холодного прогона.',table(['Вход','TTFT, с','Wall, с','Декод, ток/с'],med),
        'На 256К в первой серии обнаружено ухудшение TTFT на 107 мс. Для проверки на каждой длине дополнительно сделаны шесть пар на одном общем прогретом префиксе в порядке 03, 30, 30, 03, 03, 30. Указаны медианы по режимам и отдельная медиана парных разностей. Малые разницы при шести парах не дают оснований заявлять ускорение APC.',
        table(['Вход','Кэш, ток.','Префил, с','TTFT, с','Видимый текст, с','Wall, с','Δ TTFT пар, мс'],rows),
        table(['Вход','Выход, ток.','Декод, ток/с','Окно, мс','Принятие, %','Окон'],dec),
        'Прогретые запросы имеют остатки 2048 / 1792 / 1280 токенов. Счётчики новых ядер на горячем аудите нулевые. Для изображений mm_queries=0 в этих проверках, поэтому процент попаданий мультимодального кэша не определён. По текстовому префиксу количество попаданий совпало с engine_cached.',
        '## Разделение вклада на 128К']
    batch=read('tp2_ablation.csv')
    assert [r['mode'] for r in batch]==list('3210')
    t=float(batch[-1]['prefill_s'])
    s.append(table(['Режим','Префил, с','Прирост','TTFT, с','Wall, с'],[[{'0':'H17','1':'B8','2':'C4','3':'Вместе'}[r['mode']],fmt(r['prefill_s']),gain(t,float(r['prefill_s'])),fmt(r['ttft_s']),fmt(r['wall_s'])] for r in batch]))
    s.append('Независимые холодные сессии, в порядке строк. Эта серия проверяет вклад компонентов и разворот порядка относительно первой пары 128К. Температура, тактовая частота и повторная подготовка входа могут влиять на короткие запросы.')
    kl=read('tp2_kl.csv')
    total=sum(int(r['positions']) for r in kl)
    assert total==372 and all(r['positions']==r['common']==r['same_bits'] and not float(r['max']) for r in kl)
    nlogits = format(total*248320, ",").replace(",", " ")
    s+=['## Точность',f'В шести сравнениях холодных и прогретых префиксов совпали все {total} позиции по 248 320 значениям ({nlogits} логитов на сборку). Попарная KLD везде нулевая. Проверены первые логиты и обе половины каждой позиции, зафиксированной K7. Полное сравнение выполняется отдельно от проверки ID. Повторное использование того же запроса означает, что эти позиции не являются независимой выборкой.',
        'В дополнительных 12 сравнениях побитово совпали логиты при обработке с нуля и с кэшем для каждой из сборок, а также на прогретых префиксах относительно сохранённых H15 (new…005) и H17 (new…006). На каждой длине совпали все ID и текст. Все 72 запроса прошли проверку ответа и завершились штатно. Зацикливания в этих коротких ответах не наблюдалось. Проверка не оценивает устойчивость на длинной свободной генерации.',
        'Число вызовов новых ядер на холодных аудитах показано отдельно для рангов 0 и 1.']
    body=[]
    for k in sizes:
        r=next(r for r in per(data,k) if r['tag'].startswith('bits') and r['pp_mode']=='3' and not int(r['cached']))
        hits=sorted(ast.literal_eval(r['routes']))
        body.append([f'{k}К',*[' / '.join(h[i] for h in hits) for i in [2,3,4]]])
    s.append(table(['Вход','B8','C4 dense','C4 compact'],body))
    s.append('[Основная серия](tp2_times.csv) · [Чередование на прогретом кэше](tp2_warm.csv) · [Вклад двух ядер](tp2_ablation.csv) · [Побитовая проверка](tp2_kl.csv) · [Дополнительная проверка](tp2_crosscheck.csv) · [Сводка](tp2_summary.csv) · [Аппаратные счётчики](hardware/tp2.csv).')
    (root/'RESULTS.md').write_text('\n\n'.join(s)+'\n')
if __name__=='__main__':report()
