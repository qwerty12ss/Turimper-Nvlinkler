"""Summarize phase times on both cards. Reject insufficiently covered hardware intervals."""
from tp2_tables import read,table,fmt,st,root,pair
from pathlib import Path
assert __debug__
def create():
    folder=root/'hardware'
    def ordered(seq):
        return sorted(seq,key=lambda r:(int(r['tag'][4:7]),int(r['tag'][8]),int(r['gpu'])))
    phases=ordered([r for r in read('hardware/tp2.csv') if r['cached']=='0'])
    rows=ordered([r for r in phases if r['phase']=='prefill'])
    assert len(rows)==12
    s=['# Профиль двух RTX 2080 Ti',
       'Выделенные запросы с сохранением полных логитов. Сбор Nsight Systems tu10x на GPU 3 и 4, целевая частота 3000 Гц. Время фаз из событий CUDA на рабочих процессах. Взвешивание по длительности попавшей в фазу части интервала. Интервалы в 1 мс и длиннее отсекаются. Привязка часов через начало запроса и синхронизацию после unpack. В исходных CSV сохранены погрешность привязки и признак usable. Для сравнения чистой скорости используются отдельные запросы.',
       '## События CUDA, холодный запрос',
       'Длительности указаны в мс. Берётся среднее двух рангов, которые работают параллельно. Внутренние границы определены в H13. Вычисления между prepared и last_chunk включают трансформер и обмены. Передача состояния включает упаковку, seed и подготовку головы. Первое окно является частью декода. Запись всех логитов увеличивает время проверки и декода.']
    times=[]
    for k in (128,256,512):
        for m in '03':
            def metric(name):
                sub=[float(r['ms']) for r in phases if r['phase']==name and r['tag'].startswith(f'bits{k}p{m}-')]
                assert len(sub)==2
                return fmt(st.mean(sub),2)
            times.append([str(k)+'К',('H17' if m=='0' else 'B8+C4'),*[metric(a) for a in ['prepare','prefill','handoff','worker_ttft','first_window','decode']]])
    s.append(table(['Вход','Сборка','Подготовка','Префил','Передача','До ID','Первое окно','Декод'],times))
    core=[];links=[]
    for r in rows:
        mode='H17' if r['tag'][8]=='0' else 'B8+C4'
        left=[r['tag'][4:7]+'К',mode,r['gpu']]
        def val(key):return fmt(r[key],2) if r['usable']=='True' else '—'
        core.append([*left,fmt(r['coverage_pct'],2),*[val(n) for n in ('sm_active','sm_issue','tensor_or_fp16','warps','dram_read','dram_write')]])
        links.append([*left,*[val(n) for n in ('nv_rx_req','nv_rx_res','nv_tx_req','nv_tx_res','pcie_rx','pcie_tx')]])
    s+=['## Префил по картам, %',table(['Вход','Сборка','GPU','Покрытие','SM active','Issue','Tensor/FP16','Варпы','DRAM R','DRAM W'],core),
        table(['Вход','Сборка','GPU','NV RX req','NV RX res','NV TX req','NV TX res','PCIe RX','PCIe TX'],links),
        'Показатель Tensor Active / FP16 Active совмещён. Относительная активность варпов не даёт achieved occupancy конкретного ядра. NVLink показан отдельно по запросам и ответам. Величины относятся к интервалу, который сам сократился при ускорении. Рост процента не обязательно означает большее суммарное число байтов.',
        'В каждом каталоге [hardware](hardware/) находятся имена счётчиков, alignment.csv, phases.csv и subphases.csv. Полные числовые ряды для 128К, 256К и 512К приведены по фазам, включая горячий запрос. В конце записи возможна потеря хвоста, в частности у повторов 128К. Для 512К оставлено три секунды на завершение сбора. Пропущенные измерения не заменялись нулями.',
        'На 512К длительность фазы между prepared и last_chunk сократилась на 6,187 с в профиле. У обеих карт чтение DRAM снизилось примерно с 24,6 до 21,9%, запись выросла с 9,2 до 9,9%. При снижении SM active на 1,3–1,6 п. п. совмещённая активность Tensor/FP16 выросла на 1,5–1,6 п. п. Загрузка NVLink по входящим запросам изменилась с 3,7–3,8 до 4,0–4,1%. PCIe RX остался около 32%. Выигрыш согласуется с сокращением работы внутри префила. Средние значения по фазе недостаточны для установления причин простоев в отдельных инструкциях.',
        'L2 hit, достигнутая occupancy и stall reasons доступны только в архивном NCU для прежнего sparse-ядра. На RTX для этой серии собраны системные счётчики Nsight Systems. Профиль Nsight Compute отдельных новых ядер на RTX не снимался. CMP 50HX не поддерживает аппаратный сбор через NCU и CUPTI. Расход регистров, shared и статические инструкции проверены по ptxas и SASS.']
    (root/'HARDWARE.md').write_text('\n\n'.join(s)+'\n')
if __name__=='__main__':create()
