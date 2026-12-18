"""One fixed-length workload per type. Adjacent runs measure exact prefix reuse."""
import hashlib
from pathlib import Path
import json
import time
NEW=[
    "Почему зимой на окнах появляются узоры? Объясни школьнику, добавь небольшой эксперимент и вывод. Около 230 слов.",
    "Write a self-contained Python function that computes connected components of a directed graph ignoring edge direction, plus 3 tests and an explanation.",
    "Есть кошелёк с 8 красными, 5 синими и 7 серыми фишками. Достаём четыре фишки без возвращения. Найди вероятность увидеть три цвета. Проверь другим способом.",
    "Выпиши первые 100 натуральных чисел и квадраты этих чисел. Формат строки «n, n²».",
    "Сочини рассказ на 350 слов про угрюмого капитана, который впервые завёл котёнка. Начни с диалога.",
    "In C++17, implement a small bounded FIFO with an efficient push and pop. Explain memory use and add a test program.",
    "Сравни две схемы резервного копирования документов. Расскажи, как проверить восстановление, с примерами команд и простым планом на месяц.",
    "Найди количество способов покрасить 8 вершин правильного восьмиугольника в 3 цвета так, чтобы соседние вершины были разного цвета. Повороты различаются.",
]

def fixed_input(session,root,index,size):
    q=NEW[index]
    if not size:return q
    a='Ниже — выдержка из технических материалов, затем отдельное задание.\n'
    end='\nКонец материалов. Выполни только это задание.\n'+q
    files=[root.parent/'docs'/name for name in ('HISTORY.md','TURING.md','LITERATURE.md')]
    body='\n'.join(f.read_text() for f in files[index%3:]+files[:index%3])
    lo=0;hi=len(body)
    assert len(session.encode(a+body+end,'low'))>size
    while hi-lo>1:
        mid=(lo+hi)//2
        if len(session.encode(a+body[:mid]+end,'low'))>size-6:hi=mid
        else:lo=mid
    stem=a+body[:lo]
    delta=size-len(session.encode(stem+end,'low'))
    for k in (delta,delta+1,delta-1,delta+2):
        text=stem+' x'*k+end
        if len(session.encode(text,'low'))==size:return text
    raise AssertionError('token boundary not found')

def integrated(session,root,save='integrated',sizes=(0,3840),indices=range(8),limit=256,baseline=False):
    from service import Session
    path=root/'experiments/profile'/(save+'.json')
    out=[]
    for size in sizes:
        for i in indices:
            prompt=fixed_input(session,root,i,size)
            session.prefix=None
            results={}
            for name in (['cold','warm','direct'] if baseline else ['cold','warm']):
                if name=='direct':session.decode=Session.decode.__get__(session)
                start=time.perf_counter()
                try:r=session.ask(prompt,limit,reuse=True)
                finally:
                    if name=='direct':del session.decode
                r['wall_ms']=round(1000*(time.perf_counter()-start),3)
                r.pop('text')
                r['prefill_tps']=round(1000*(r['input_tokens']-r['cached'])/r['ttft_ms'],2)
                assert r['cached']==(0 if name=='cold' else r['input_tokens'])
                results[name]=r
                print(i,name,r['input_tokens'],r['ttft_ms'],r['output_tokens'],r['decode_tps'],r['sha256'][:7],flush=True)
            out.append(dict(id=i,prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),**results))
            path.write_text(json.dumps(out,indent=2))
            assert len(set(r['sha256'] for r in results.values()))==1
    return out
