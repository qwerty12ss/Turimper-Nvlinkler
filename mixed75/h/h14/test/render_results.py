"""Render the two different latencies, plus performance, from an exported acceptance directory."""
import csv
from pathlib import Path
from statistics import median
import sys

TASKS = {'guide':'Аудиогид', 'print':'Типография', 'scene':'Three.js'}


def num(x,prec=2,sign=False):
    return format(float(x),('+' if sign else '')+',.'+str(prec)+'f').replace(',',' ').replace('.',',').replace('-','−')


def render(directory):
    def load(name):
        with (directory/(name+'.csv')).open(newline='') as f:
            return list(csv.DictReader(f))

    pairs = load('pairs')
    raw = load('requests')
    if len(pairs)!=6 or len(load('kld'))!=6:
        raise ValueError('Need all six pairs and KL audits')
    def key(r):
        return r['k']+'К | '+TASKS[r['task']]

    def show(r,col,n=2):
        return ' → '.join(num(r[col+a],n) for a in ('13','14'))

    def row(*cells):
        print('|',' | '.join(str(x) for x in cells),'|')

    print('# Шесть пар H13 → H14 с изображением')
    print()
    print('В ячейках слева H13, справа H14. Повтор — тот же запрос после прогрева с тем же ключом в том же сеансе. Для H14 использована проверенная подпись. Время дано в секундах, если единицы не указаны отдельно.')
    print()
    print('## Время с прогретым кэшем')
    print()
    row('Вход','Задача','До первого ID','Выигрыш, мс','До видимого текста','Полное время','Выигрыш за весь запрос, мс')
    row('---','---','---:','---:','---:','---:','---:')
    for r in pairs:
        row(key(r),show(r,'warm_ttft',3),num(r['warm_saved_ms'],0,True),show(r,'warm_visible'),
            show(r,'warm_wall_s'),num(1000*(float(r['warm_wall_s13'])-float(r['warm_wall_s14'])),0,True))
    print()
    print('Первый ID может относиться к рассуждению. Видимый текст начинается с первого непустого content. Полное время включает ожидание до первого ID и завершение HTTP-потока.')
    print()
    print('## Где использован кэш')
    print()
    row('Вход','Задача','KV обеих версий','Осталось для GPU','Повторные текстовые ID H14','Шаблон и токенизация, мс','Префил хвоста на сервере, мс')
    row('---','---','---:','---:','---:','---:','---:')
    for r in pairs:
        u=[x for x in raw if x['k']==r['k'] and x['task']==r['task'] and x['phase']=='warm']
        u.sort(key=lambda x:x['engine'])
        assert [x['engine'] for x in u]==['H13','H14']
        row(key(r),num(r['cached14'],0),num(u[1]['remaining'],0),num(r['reused14'],0),show(r,'encoder_ms',1),
            ' → '.join(num(float(x['prefill_s'])*1000,1) for x in u))
    print()
    print('CPU повторно использует точные текстовые сегменты. GPU работает с целыми блоками префикса, включая мультимодальный ввод. Эти два счётчика измеряют разные операции, их нельзя складывать. В H13 повторных ID токенизатора нет.')
    print()
    print('## Скорость')
    print()
    row('Вход','Задача','Префил без APC, ток/с','Δ, %','Декод с APC, ток/с','Δ, %','Окно с APC, мс','Принятие с APC, %')
    row('---','---','---:','---:','---:','---:','---:','---:')
    for r in pairs:
        row(key(r),show(r,'cold_pp',0),num(r['gain_pp'],2,True),show(r,'warm_decode'),num(r['gain_decode'],2,True),
            show(r,'warm_window_ms',3),show(r,'accept'))
    print()
    row('Вход','Задача','Холодный префил, с','Холодный TTFT, с','Холодный декод, ток/с','Окно без APC, мс')
    row('---','---','---:','---:','---:','---:')
    for r in pairs:
        row(key(r),show(r,'cold_s'),show(r,'cold_ttft'),show(r,'cold_decode'),show(r,'cold_window_ms',3))
    print()
    print('Холодный вход означает новый префикс при уже загруженных весах. Время аудита логитов исключено из скоростей. На каждую задачу и сборку приходится один обычный прогон без попаданий и один с попаданиями.')
    print()
    print('## Распределения и качество')
    print()
    row('Вход','Задача','Выходных ID H14','Из них рассуждений','Побитово равных позиций','Средняя KLD','Исходная оценка /16','С поправками /16')
    row('---','---','---:','---:','---:','---:','---:','---:')
    for r in pairs:
        j,=[x for x in load('kld') if x['k']==r['k'] and x['task']==r['task']]
        w,=[x for x in raw if x['k']==r['k'] and x['task']==r['task'] and x['phase']=='warm' and x['engine']=='H14']
        row(key(r),num(r['generated14'],0),num(w['reasoning_tokens'],0),num(j['same_bits'],0),
            format(float(j['mean']),'.8g'),show(r,'raw',0),show(r,'review',0))
    print()
    print('Каждая позиция соответствует всему словарю из 248 320 логитов. Сравнение проведено с H13 на одинаковом префиксе. Количество позиций суммируется один раз на пару.')
    print()
    print('## Сводка парных изменений')
    print()
    row('Вход','Пар','TTFT короче','Медиана выигрыша TTFT, мс','Медиана выигрыша всего запроса, мс','Префил, %','Декод с кэшем, %')
    row('---','---:','---:','---:','---:','---:','---:')
    for k in ('256','512',None):
        group=[r for r in pairs if not k or r['k']==k]
        saved=[float(r['warm_saved_ms']) for r in group]
        wall=[1000*(float(r['warm_wall_s13'])-float(r['warm_wall_s14'])) for r in group]
        row(k+'К' if k else 'Обе длины',len(group),sum(x>0 for x in saved),
            num(median(saved),0,True),num(median(wall),0,True),
            *(num(median(float(r[c]) for r in group),2,True) for c in ('gain_pp','gain_decode')))
    print()
    print('Медианы посчитаны по изменениям внутри пар. Данные не дают оценки разброса повторов одной и той же задачи.')
    print()
    print('[Методика](REPLAY.md) · [Первичные времена и счётчики](acceptance/requests.csv) · [Итог по парам](acceptance/pairs.csv) · [Проверки KLD](acceptance/kld.csv) · [Оценки](acceptance/quality.csv)')


if __name__=='__main__':
    render(Path(sys.argv[1]))
