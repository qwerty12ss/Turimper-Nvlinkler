"""Regenerate PROFILE.md from the committed, anonymized tables. Standard library only."""
import csv
from pathlib import Path
from statistics import median,mean
from collections import defaultdict

root=Path(__file__).resolve().parents[1]
src=root/'results/profile'
def read(p):
    with (src/p).open(newline='') as f:
        return list(csv.DictReader(f))

def val(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')
def cell(x):
    return str(x) if not isinstance(x,float) else val(x)
out=[]
def text(t):
    out.extend([t,''])
def table(head,rows):
    out.extend(['| '+' | '.join(head)+' |','|:--|'+'--:|'*(len(head)-1)])
    for row in rows:
        assert len(row)==len(head)
        out.append('| '+' | '.join(map(cell,row))+' |')
    out.append('')

ks=(128,256,512)
st={k:read(f'phases{k}.csv') for k in ks}
hw={k:read(f'hw{k}.csv') for k in ks}
within={k:read(f'within{k}.csv') for k in ks}
kernels={k:read(f'kernel_stages{k}.csv') for k in ks}
cold={int(r['k']):r for r in read('../all9.csv') if r['tag']=='coldbest'}
marked={int(r['size_k']):r for r in read('instrumented.csv')}
def phase_name(ph):
    return 'префил' if ph=='pp' else 'декод'
def stage(k,ph,cols):
    return mean(sum(float(r[c]) for c in cols)*(int(r['count']) if ph=='pp' else 1) for r in st[k] if r['phase']==ph)
groups=[('QSA',['QSA']),('Gated DeltaNet',['GDN']),('MoE и маршруты',['MoE']),('Гиперсвязи',['HC']),('PLE',['PLE']),('DFlash2 до кандидатов',['DFlash']),('Проекция и кандидаты',['candidates']),('Логиты и проверка',['verify']),('Запись состояния',['commit']),('Отдельные all-reduce',['TP']),('LRU и переназначение',['cache']),('Подготовка шага',['setup']),('Хвост слоя',['tail'])]
text("""# H9 · профиль двух RTX 2080 Ti 22 ГиБ с NVLink

15 декабря 2026 года. Одна последовательность TP2, K7, смешанные эксперты FP8 и NVFP4, PLE в RAM, FP8 KV, кэш префикса включён, попаданий на входе нет. Изображение лисы на 1 024 токена учтено внутри длины. На 128K и 512K задача требовала вернуть правку HTML в JSON, на 256K — unified diff. Граф B для первых двух длин и S для 512K. Везде high, температура 0, seed 7.

**На 512K основная статья префила — QSA. В окне декода больше всего занимает MoE.** Два смешанных ядра W13 и W2 занимают около трёх миллисекунд, остальное время MoE включает другие операции. У них высокая нагрузка на DRAM при небольшой активности тензорного конвейера. Это измерение отдельных проекций. Весь декод чередует доступ к памяти, арифметику, зависимости и обмен.

## Цена профилирования

В парах слева чистая H9, справа инструментированная копия H9. Префил и декод в ток/с. Первое ожидание измерял клиент. Окно вычислено по счётчику предложений движка. Одна пара на каждый вход. Сюда входят различия состояния процесса, тактирования, нагрузки хоста и накладные расходы измерения.""")
rows=[]
for k in ks:
    a,b=cold[k],marked[k]
    def pair(col,n=2):
        return ' / '.join(val(float(r[col]),n) for r in (a,b))
    rows.append([str(k)+'K',pair('prefill_tps',0),pair('decode_tps',1),pair('ttft_s'),pair('prefill_s'),pair('decode_s'),
                 val(float(a['window_ms']))+' / '+val(1000*float(b['decode_s'])/float(b['windows'])),
                 f"{int(float(b['accepted']))} / {int(float(b['proposed']))}",b['generated']])
table(['Вход','Префил','Декод','TTFT, с','Префил, с','Декод, с','Окно, мс','K7, принято','ID совпали'],rows)
text("""Сверены входные ID, изображение, все 3 573 выходных ID с рассуждениями, видимый текст, принятие и число окон. Карточки прошли по 6 проверок, diff прошёл 7 проверок содержимого. Для применения diff требовалось дописать перевод строки в конце. [Результаты запросов](results/profile/instrumented.csv) и [отдельный аудит KLD](MEASUREMENTS.md). В этом профиле нет записи содержимого ответов или логитов.

## Разбор критического пути

Границы участков заданы CUDA-метками. Среднее между двумя параллельными рангами. Вложенное время явно размеченных all-reduce и LRU вычтено из родительского этапа. Другие обмены, в том числе all-gather, остаются в своём модуле. На границах есть ожидание, стоимость меток и небольшие хвосты соседних операций. Точность округления в таблице не является точностью измерения.""")
for ph,caption in [('pp','Префил целиком, мс'),('dec','Декод, мс за проход графа')]:
    text('### '+caption)
    rows=[]
    for name,cols in groups+[('Всего',['ms'])]:
        vals=[stage(k,ph,cols) for k in ks]
        rows.append([name,*[val(x,3 if ph=='dec' else 1) for x in vals],val(vals[2]*100/stage(512,ph,['ms']),1)+'%'])
    table(['Участок','128K','256K','512K','Доля 512K'],rows)
text("""Префил по меткам охватывает работу от первого до последнего шага префила. Подготовка картинки, токенизация, очередь и выдача текста могут выходить за эти границы. Выделить независимое время зрительного энкодера из разности TTFT и префила нельзя. Декод включает завершающий проход, поэтому на один запрос приходится на один проход больше, чем полезных предложений в счётчике K7. Раскладывать чистые 17,43 мс по долям трассы 512K без поправок нельзя.

### Разброс по картам

Строки префила описывают чанки, декода — проходы графа. Время CUDA-ядер суммируется, поэтому параллельные запуски могут перекрываться. Паузы отражают интервалы без зарегистрированного запуска между отметками. Они включают синхронизации, копирование и другую работу. Длительности меток уже входят в итог.""")
table(['Вход','GPU','Этап','Шагов','Среднее, мс','p50','p95','Макс.','Ядра, мс','Паузы','Перекрытие','Метки','Запусков'],[
 [str(k)+'K',r['gpu'],phase_name(r['phase']),r['count'],*[float(r[x]) for x in ['ms','median_ms','p95_ms','max_ms','kernel_sum_ms','idle_ms','overlap_ms','mark_ms']],r['total_kernels']] for k in ks for r in st[k]])
text('## Ядра, на которые уходит время\n\nСумма длительностей запусков с одинаковыми именами внутри этапа, усреднённая по двум картам. Объединены разные потоки и сетки запуска. Префил дан за весь вход, декод за один проход. Метки исключены. По каждому этапу можно открыть полную таблицу ниже.')
for ph in ['pp','dec']:
    d=defaultdict(lambda:[0.,0.,0.])
    for j,k in enumerate(ks):
        for r in kernels[k]:
            if r['marker']=='1' or r['phase']!=ph:continue
            name=r['name'].replace('(anonymous namespace)::','')
            grid=r['grid']
            if 'cutlass::Kernel2' in name:name='GEMM '+grid
            elif name.startswith('humming<'):name='Humming '+grid
            else:name=name.split('<')[0][:65]
            d[r['region'],name][j]+=float(r['total_ms' if ph=='pp' else 'ms_per_step'])/2
    table([phase_name(ph).capitalize()+' · этап','Ядро','128K, мс','256K, мс','512K, мс'],[[k[0],'`'+k[1]+'`',*[val(x,3) for x in v]] for k,v in sorted(d.items(),key=lambda z:-sum(z[1]))[:16]])
text("""## Загрузка в ходе запроса

Nsight Systems, TU10x, задано 10 кГц на каждом GPU. SM Active отражает активность мультипроцессоров, SM Issue — выдачу инструкций. Warps — активные вычислительные варпы. На Turing датчик Tensor Active / FP16 Active общий для тензорного конвейера и FP16×2. Проценты чтения и записи DRAM отражают пропускную способность. Место в видеопамяти измерено отдельно.

На обоих GPU во всех трёх записях Nsight Systems зарегистрировано переполнение буфера счётчиков. Усреднялись только доступные интервалы длительностью менее 0,5 мс с весом по времени. Пропуски не заполнялись. Покрытие дано для каждой строки, возможна систематическая погрешность. В [независимой трассе CUPTI](results/profile/integrity.csv) потерянных и повреждённых событий ядра нет.""")
table(['Вход','GPU','Этап','SM, %','Issue, %','Warps, %','Tensor + FP16×2, %','DRAM R, %','W, %','Покрытие, %','Выборок'],[
 [str(k)+'K',r['gpu'],phase_name(r['phase']),*[float(r[x]) for x in 'sm_active sm_issue warps tensor_or_fp16x2 dram_read dram_write coverage_pct'.split()],r['samples']] for k in ks for r in hw[k]])
text('### Внутри отдельных этапов\n\nСредние отобранных подынтервалов за 512K. Между границами участка и окном выборки оставляли по 250 мкс, для конкретных ядер по 200 мкс. Должно остаться хотя бы 40 выборок. Долгие сегменты представлены сильнее. Короткие участки могут совсем не попасть в выборку. Для 128K и 256K, а также для проверки чувствительности к отступу 50 мкс на всех длинах см. within*.csv. На уровне этих отступов возможна ошибка привязки часов разных инструментов.')
table(['Этап','Участок','GPU','Замерено, мс','Интервалов','SM, %','Issue, %','Warps, %','Tensor + FP16×2, %','DRAM R, %','W, %'],[
 [phase_name(r['phase']),r['region'],r['gpu'],float(r['in_ms']),r['samples'],*[float(r[x]) for x in 'sm_active sm_issue warps tensor_or_fp16x2 dram_read dram_write'.split()]] for r in within[512] if float(r['guard_us'])>=200])
text('### NVLink и PCIe\n\nЗагрузка по счётчикам User Data, в процентах. Направление относительно каждой карты. NVLink разделяет запросы и ответы. Нулевое значение после округления не доказывает отсутствия обменов.')
table(['Вход','GPU','Этап','PCIe RX','PCIe TX','NVLink RX запросы','TX запросы','RX ответы','TX ответы'],[
 [str(k)+'K',r['gpu'],phase_name(r['phase']),*[float(r[x]) for x in 'pcie_rx pcie_tx nv_rx_req nv_tx_req nv_rx_res nv_tx_res'.split()]] for k in ks for r in hw[k]])
text('### Видеопамять, частоты и питание\n\nПериод опроса датчиков около 100 мс. Средние частоты, напряжение и мощность. Для температуры ядра и занятой VRAM указаны максимумы. Для свободной VRAM указан минимум. Место учитывается по устройству целиком. В показаниях памяти нет отдельной достоверной температуры GDDR6. Максимальный из внутренних датчиков сохранён как hot_candidate, его назначение не подтверждено.')
table(['Вход','GPU','Этап','Ядро, МГц','Память, МГц','мВ','Вт','Пик Вт','°C','VRAM, МиБ','Свободно, МиБ'],[
 [str(k)+'K',r['gpu'],phase_name(r['phase']),*[val(float(r[x]),1) for x in 'MHz mem_MHz mV power_W power_W_max core_C_max used_MiB_max free_MiB_min'.split()]] for k in ks for r in hw[k]])
text("""## Nsight Compute отдельно для смешанного MoE

Библиотека libmixed2.so из H9. Изолированно проиграны сохранённые входы слоя 20 из прежнего контрольного прогона D, по одному окну на каждую длину и карту. При 64 назначениях в них соответственно 36, 34 и 30 уникальных экспертов. Измерен второй из трёх запусков. Серия включает подготовку маршрутов order64, W13 mix13, W2 mix2 и суммирование sum8. Параметры W13=4, W2=21. При рабочем запуске H9 подготовка маршрутов может объединяться с другими операциями. Данные этого теста нельзя выдать за покомпонентный счётчик живого запроса.

Профилировщик повторяет ядра для сбора метрик и очищает кэши между повторами. Частоты не фиксировались. Ниже медианы шести наблюдений для каждого ядра. Tensor Pipe измерен отдельно, в процентах от устойчивого пика во время активности. SM и DRAM приведены относительно устойчивого пика за всё время ядра. L2 — доля попавших в кэш секторов, long scoreboard — ожидание зависимостей длинных операций памяти, occupancy — активные варпы относительно максимума.""")
rows=[]
for m in ('order64','mix13','mix2','sum8'):
    d=[x for x in read('ncu.csv') if x['kernel']==m]
    assert len(d)==6
    def med(x):return median(float(v[x]) for v in d)
    rows.append([m,med('ns')/1e3,*[med(x) for x in ['sm','tensor','dram','L2','occ','long_score','eligible']],med('read')/2**20,med('write')/2**20])
table(['Ядро','мкс','SM, %','Tensor Pipe, %','DRAM, %','L2, %','Occupancy, %','Long scoreboard, %','Готовых варпов/цикл','R, МиБ','W, МиБ'],rows)
text("""Около 82% DRAM у обеих проекций и 0,19 готового варпа за цикл согласуются с ожиданием чтений. Высокое заполнение SM само по себе этого не решает. Низкий процент Tensor Pipe не означает, что весь остаток времени можно выиграть переносом арифметики на тензорные ядра. В QSA префила и в рекуррентной части GDN соотношения другие. Приоритеты для будущих тестов — сокращение трафика W13/W2 без изменения порядка вычислений, плотные проекции GDN и чтение истории QSA на длинном входе.

## Данные

Время в CSV дано в миллисекундах, если единицы не обозначены иначе. steps содержит каждый шаг каждой карты со счётчиками внутри окна. Начало шкалы отдельное для каждого ранга. phases даёт сводку. kernels разделяет имена CUDA, grid, block и stream, включая p95 и максимальное время. kernel_stages добавляет привязку к модулям. regions — длительность каждого участка по меткам. hw содержит усреднённые показатели платы и p95 аппаратных счётчиков. В phases и steps для среднего берутся только интервалы, полностью помещающиеся в шаг, в hw учитывается выборка по её правой границе. thermal хранит отдельные опросы. [Все 24 запуска Nsight Compute](results/profile/ncu.csv) · [Инструменты](profiling/README.md).""")
def links(k,names):
    return ' · '.join(f'[{x}](results/profile/{x}{k}.csv)' for x in names.split())
table(['Вход','Время','Ядра','Загрузка'],[[str(k)+'K',links(k,'phases steps regions'),links(k,'kernels kernel_stages'),links(k,'hw within thermal')] for k in ks])
(root/'PROFILE.md').write_text('\n'.join(out).rstrip()+'\n')
