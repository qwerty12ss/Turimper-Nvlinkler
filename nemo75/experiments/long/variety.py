"""Full request timings, including return to short contexts after a long prompt."""
from experiments.long.needle import generate
from service import Session
import hashlib

# Each prompt embeds facts needed for an answer. Tasks differ from calibration.
TASKS=[
    ('В районном музее открыли зал «Скворец». В витрине номер 29 выставлен морской хронометр.',
     'Что выставлено в витрине номер 29 зала «Скворец»? Начни с названия предмета. Напиши детям, как им пользовались и зачем его брали в море. Разбери на простом примере.',
     'хронометр'),
    ('По обмерам лодочной станции «Мелок», на каждом из 17 причалов по 23 лодки, из них по 6 требуют ремонта.',
     'Сколько исправных лодок на станции «Мелок»? Покажи два способа решения и проверь результат на небольшом примере с другим числом причалов.',
     '289'),
    ('Сводка с выставки «Акварель». Наиболее популярный экспонат — деревянный калейдоскоп.',
     'Представь, что ты куратор выставки «Акварель». Напиши короткий рассказ с диалогом про её самый популярный экспонат, сохрани название экспоната и материал.',
     'калейдоскоп'),
    ('The Python function requested by the Sandpiper project must be called merge_spans. Inputs are sorted half-open integer ranges. Adjacent spans must be merged.',
     'Implement the Python function described by the Sandpiper project. Use the specified name. Include two tests and explain your loop invariant.',
     'merge_spans'),
    ('В каталоге метеостанции «Ухта-3» записано, что в утренней сводке пропущен параметр «влажность».',
     'Какой параметр пропущен в утренней сводке «Ухта-3»? Начни с его названия. Подготовь инструкцию, как его измерять и каких ошибок избегать.',
     'влажност'),
    ('The temporary data table for Beacon Festival is named ticket_moves. It has columns ts, counter_id and signed_count.',
     'Write a PostgreSQL query on the Beacon Festival table to find the running total for each counter, grouping events with the same timestamp before computing the sum. Include sample inputs and expected results.',
     'ticket_moves'),
    ('В номинации «Зимний макет» первое место получил проект «Фиолетовый маяк».',
     'Для победителя в номинации «Зимний макет» составь короткое поздравление, укажи название проекта. Затем предложи придуманный тобой план выставки на следующую неделю.',
     'фиолетов'),
    ('В путеводителе по посёлку «Околица» сказано, что вверх по ручью всего три моста, самый дальний называется Берёзовым.',
     'Как называется самый дальний мост в посёлке «Околица»? Подготовь прогулочный маршрут из центра к этому мосту с тремя остановками. Добавленные детали пометь как придуманные.',
     'берёзов'),
]

def context_question(s,root,target,i,part):
    clue,q,key=TASKS[i]
    content=('\n'+clue+'\n','\nКонец материалов.\n'+q)
    return generate(s,root,target,part,task=content),key

def varied(session,tag,grid,limit=768,trials=1,control=True):
    path=here/'experiments/long'/(tag+'.json')
    rows=[]
    for rep in range(trials):
        for size,i,part in grid:
            text,key=context_question(session,here,size-limit,i,part)
            session.prefix=None
            m.place(getattr(m,'prefetch_profile',m.prior))
            row=dict(id=i,length=size,trial=rep,position=part,prompt_hash=hashlib.sha256(text.encode()).hexdigest())
            print('variety',size,i,part,'start',time.strftime('%T'),flush=True)
            for mode in (['cold','warm','direct'] if control else ['cold','warm']):
                if mode=='direct':session.decode=Session.decode.__get__(session)
                for d in (0,1):torch.cuda.reset_peak_memory_stats(d)
                try:r=session.ask(text,limit,reuse=True)
                finally:
                    if mode=='direct':del session.decode
                assert r['input_tokens']==size-limit
                assert r['cached']==(0 if mode=='cold' else size-limit)
                visible=r.pop('text')
                r.update(stats=cache.check(False),keyword=key in visible.lower(),visible_chars=len(visible),
                         mem=memory_stats(),slots=m.resident_average,cut=session.spec.mirror.cut,
                         prefill_tps=round((r["input_tokens"]-r["cached"])*1000/r["ttft_ms"],2))
                row[mode]=r
                print('variety',size,i,mode,r['prefill_tps'],r['ttft_ms'],r['output_tokens'],r['decode_tps'],r['sha256'][:7],r['keyword'],r['cut'],flush=True)
                assert r['sha256']==row['cold']['sha256']
            rows.append(row)
            path.write_text(json.dumps(rows,indent=2))
    cache.check(True)
    return rows
