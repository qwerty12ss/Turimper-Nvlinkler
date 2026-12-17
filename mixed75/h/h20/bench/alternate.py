"""One independent A→B→A→test→A trajectory after locking the population."""
from live18 import *
import csv
goals=[
    ('research','Изучи SegmentCache. Объясни, от чего зависит порядок вытеснения и влияет ли чтение на TTL. Код пока не пиши.'),
    ('implementation','Реализуй в extension.py функцию peek(cache, scope, text). Верни независимый список ID для действующей записи или None. Не меняй порядок LRU, TTL или состояние, не вызывай токенизатор. Сохрани потокобезопасность. Тесты позже.'),
    ('review','Вернёмся к исследованию. Прочитай extension.py и проверь поведение ровно в момент истечения TTL и гонку между двумя lookup на промахе. Только анализ, файлы не меняй.'),
    ('test','Теперь напиши регрессионные unittest в test_regression.py для peek с подменным временем. Проверь границу TTL, неизменность LRU, независимость списка и промах. Запусти их и при необходимости исправь.'),
    ('review','По результатам работы объясни, что ещё стоит проверить в многопоточном режиме и почему. Не меняй файлы.')]
tools3=[schema('write_code','Сохранить extension.py',code='Полный текст Python-файла'),*tools[1:3],schema('read_code','Прочитать extension.py')]
def execute(name):
    worker=Agent('WSP_11',name)
    work=raw/name
    work.mkdir()
    module=sources['engine']
    shutil.copyfile(module,work/module.name)
    messages=[dict(role='system',content='Ты инженер проекта. В рабочем каталоге есть segment14.py. Используй инструменты по одному. Отвечай кратко по-русски.\n'+module.read_text())]
    idx=0
    passed=0
    for turn,(label,goal) in enumerate(goals):
        messages.append(dict(role='user',content=goal))
        for _ in range(12):
            req=dict(messages=list(messages))
            if label in ('implementation','test'):
                req.update(tools=tools3[:1] if label=='implementation' else tools3,tool_choice='auto')
            elif label=='review':
                req.update(tools=tools3[-1:],tool_choice='auto')
            row,reply=worker.call(idx,'engine','mixed',req)
            with (work/'requests.jsonl').open('a') as f:f.write(json.dumps(dict(idx=idx,p='engine',s='mixed',turn=turn,task=req,row=row))+'\n')
            messages.append(reply);idx+=1
            if not reply.get('tool_calls'):
                assert reply.get('content')
                if label=='implementation':assert (work/'extension.py').exists()
                if label=='test': assert passed
                break
            for tc in reply['tool_calls']:
                fn=tc['function'];action=fn['name']
                if action in ('write_code','write_tests'):
                    (work/('extension.py' if action=='write_code' else 'test_regression.py')).write_text(json.loads(fn['arguments'])['code'])
                    result='Сохранено';passed=0
                elif action=='read_code':
                    result=(work/'extension.py').read_text()
                elif action=='run_tests':
                    result,passed=run(work);print('tests passed',passed,flush=True)
                else:result='Нет такого инструмента'
                messages.append(dict(role='tool',tool_call_id=tc['id'],content=result))
        else:raise RuntimeError('trajectory unfinished')
    worker.bank.close();worker.s.close()
    (work/'done').touch()
def evaluate():
    sys.path.insert(0,str(D))
    from analyze import aggregate,read,same,save
    from replay19 import replay
    arm=(D/'selection').read_text().strip()
    if not (D/'results'/('mixed'+arm+'.jsonl')).exists():replay('switch2','mixed',[arm])
    q,ref=read('mixed'+arm),read('switch2')
    same(ref,q)
    steps=list(map(json.loads,(raw/'switch2/requests.jsonl').read_text().splitlines()))
    rows=[]
    for i,(label,_) in enumerate(goals):
        norm=lambda x:[r for r,a in zip(x,steps) if a['turn']==i]
        x=norm(q);a,b=aggregate(x),aggregate(norm(ref))
        rows.append(dict(turn=i,phase=label,old=b['windows'],new=a['windows'],old_rate=b['rate'],new_rate=a['rate'],
                         tokens=a['generated'],leader=x[-1]['leader'],switches=x[-1]['switches'],replacements=x[-1]['replacements']))
    save('mixed.csv',rows)
    save('mixed-total.csv',[dict(arm=k,**aggregate(seq)) for k,seq in [('H19',ref),(arm,q)]])
if __name__=='__main__':
    if not (raw/'switch2'/'done').exists():execute('switch2')
    evaluate()
