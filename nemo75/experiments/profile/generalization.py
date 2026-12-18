"""Fresh tasks, real local documents and a held-out test of the draft schedule."""
from statistics import median
import hashlib

HOLDOUT=[
    'Напиши короткий научно-популярный текст о том, почему у радуги дугообразная форма. Начни с мысленного эксперимента.',
    'Create a Rust iterator producing the run-length encoding of a sorted slice without allocating. Give tests, justify each lifetime, and mention corner cases.',
    'Придумай рассказ от лица библиотекаря про письмо, пришедшее через сто лет. Длина около 200 слов. Избегай имён известных людей.',
    'Имеется прямоугольная таблица 5 на 7 клеток. Разрешены шаги вправо по столбцам или вниз по строкам. Найди число маршрутов из левой верхней клетки в правую нижнюю мимо центральной. Обоснуй ответ.',
    'Оформи небольшое руководство о подготовке звуковой дорожки к радиопередаче. Укажи пример последовательности действий, поясни термины и дай контрольный список.',
    'Write a Python program to pretty-print an arithmetic expression tree with the minimum necessary parentheses and test associativity.',
    'Объясни двенадцатилетнему, как устроена механическая коробка передач велосипеда. Используй сравнение с ходьбой по лестнице. Добавь вопросы для самопроверки.',
    'Выпиши все пары чисел x,y от 1 до 30, для которых произведение x*y при делении на 11 даёт остаток 7. По одному примеру на строку.',
]

def holdout(session,root,save,sizes=(3840,),limit=512,control=True,ids=range(8),repeat=1):
    """Cold prefix, then reuse. Alternate schedule order between prompts."""
    from service import Session
    path=root/'experiments/profile'/(save+'.json')
    data=[]
    old=NEW[:]
    sp=session.spec
    baseline=sp.dynamic
    try:
        NEW[:]=HOLDOUT
        prompts={(i,n):fixed_input(session,root,i,n) for n in sizes for i in ids}
        for rep in range(repeat):
            for (i,n),text in prompts.items():
                target=None
                schedule=[False,True] if control else [True]
                for adaptive in schedule[::1 if (i+rep)%2==0 else -1]:
                    sp.dynamic=adaptive
                    session.prefix=None
                    # A clean prefix and an independent initial expert placement.
                    # Always charge allocation transitions to the request.
                    m.place(getattr(m,'prefetch_profile',m.prior))
                    record=dict(id=i,trial=rep,length=n,adaptive=adaptive,
                                prompt_hash=hashlib.sha256(text.encode()).hexdigest())
                    modes=['cold','warm']+(['direct'] if adaptive and control else [])
                    for mode in modes:
                        if mode=='direct':session.decode=Session.decode.__get__(session)
                        try:
                            r=session.ask(text,limit,reuse=True)
                        finally:
                            if mode=='direct':del session.decode
                        if target is None:target=r['sha256']
                        r.pop('text')
                        assert r['sha256']==target
                        assert r['cached']==(0 if mode=='cold' else r['input_tokens'])
                        r.update(slots=m.resident_average,stats=m.residency.check(False),
                                 prefill_tps=round((r['input_tokens']-r['cached'])*1000/r['ttft_ms'],2))
                        record[mode]=r
                        print('hold',i,n,adaptive,mode,r['input_tokens'],r['ttft_ms'],r['prefill_tps'],r['output_tokens'],r['decode_tps'],r['sha256'][:7],flush=True)
                    data.append(record)
                    path.write_text(json.dumps(data,indent=2))
    finally:
        sp.dynamic=baseline
        NEW[:]=old
    return data
