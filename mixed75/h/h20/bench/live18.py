"""Actual tool loop on disposable copies of local modules. Record requests only in tmpfs."""
from driver19 import *
import subprocess,tempfile,shutil
sources={'engine':Path(os.environ['h'])/'h14/src/segment14.py','dashboard':D.parents[1]/'gpu-dashboard/fan_curve.py'}
jobs=[
 ('engine','A','Проверь, что срок жизни записи SegmentCache продлевается при попадании, а при достижении границы запись протухает. Время подмени, без сна.',
 'Добавь в тот же файл проверку, что два разных scope с одинаковым текстом не делят запись.'),
 ('dashboard','A','Для validate_curve проверь монотонность температур и скоростей, принятие плато и корректное отклонение NaN.',
 'Добавь в тот же файл граничные проверки offset и случай с bool вместо числа.'),
 ('engine','B','Напиши регрессионный тест вытеснения LRU при трёх ключах. Подбери лимит для двух записей без привязки к размеру Python-объектов на конкретной машине.',
 'Дополни тот же файл тестом на изменение возвращаемого списка, оно не должно портить кэш.'),
 ('dashboard','B','Для target_speed сделай тесты интерполяции, температуры за диапазоном кривой и округления полуцелого результата с ненулевой прибавкой.',
 'В этом же файле дополнительно проверь min/max и приоритет thermal при холодном датчике.')]
def schema(name,desc,**props):
    return {'type':'function','function':dict(name=name,description=desc,parameters=dict(type='object',properties={k:dict(type='string',description=v) for k,v in props.items()},required=list(props),additionalProperties=False))}
tools=[schema('read_source','Прочитать исходный файл модуля'),schema('write_tests','Полностью заменить test_regression.py',code='Полный текст Python-файла'),schema('run_tests','Запустить unittest из test_regression.py и получить результат'),schema('read_tests','Прочитать test_regression.py')]
def run(path):
    cmd=['prlimit','--cpu=3','--as=268435456','--fsize=1048576','--','bwrap','--unshare-all','--die-with-parent','--new-session','--clearenv','--ro-bind','/usr','/usr','--symlink','usr/lib','/lib','--symlink','usr/lib64','/lib64','--symlink','usr/bin','/bin','--proc','/proc','--dev','/dev','--ro-bind',str(path),'/work','--chdir','/work','/usr/bin/prlimit','--nproc=1','--','/usr/bin/python3','-I','-B','-c',"import sys,unittest;sys.path.insert(0,'/work');unittest.main(module='test_regression', verbosity=2)"]
    with tempfile.TemporaryFile(dir=raw) as tmp:
        try:res=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=tmp,stderr=subprocess.STDOUT,timeout=8)
        except subprocess.TimeoutExpired:return 'timeout',0
        tmp.seek(0)
        data=tmp.read(131072).decode(errors='replace')
    m=re.search(r'Ran (\d+) tests? in ',data)
    return data,int(m[1]) if m and not res.returncode and data.rstrip().endswith('OK') else 0
def play(name):
    worker=Agent(os.getenv('H19_ARM','H15'),name)
    work=raw/name
    work.mkdir()
    idx=0
    for p,sid,*prompts in jobs:
        path=work/(p+sid)
        path.mkdir()
        src=path/sources[p].name
        shutil.copyfile(sources[p],src)
        target=path/'test_regression.py'
        messages=[dict(role='system',content=f'Ты работаешь в Python-проекте. Исходный модуль {src.name} доступен для чтения. Пиши компактные реальные тесты на unittest в test_regression.py. Вызывай по одному инструменту за шаг. Перед отчётом обязательно запусти тесты, при необходимости исправь и повтори. Исходники не меняй. Отчёт по-русски с фактическим результатом.')]
        for turn,goal in enumerate(prompts):
            messages.append(dict(role='user',content=goal))
            passed=0
            changed=False
            for _ in range(12):
                req=dict(messages=list(messages),tools=tools,tool_choice='auto')
                row,reply=worker.call(idx,p,sid,req)
                with (work/'requests.jsonl').open('a') as f:f.write(json.dumps(dict(idx=idx,p=p,s=sid,turn=turn,task=req,row=row))+'\n')
                idx+=1
                messages.append(reply)
                if not reply.get('tool_calls'):
                    print('DONE',p,sid,turn,passed,changed,(reply.get('content') or '')[:92])
                    assert passed and changed and reply.get('content')
                    break
                for tc in reply['tool_calls']:
                    fn=tc['function'];action=fn['name']
                    try:args=json.loads(fn.get('arguments') or '{}')
                    except ValueError:args=None
                    if not isinstance(args,dict):result='Неверный формат JSON, повтори.'
                    elif action=='read_source':result=src.read_text()
                    elif action=='read_tests':result=target.read_text() if target.exists() else 'Нет файла'
                    elif action=='write_tests' and isinstance(args.get('code'),str):
                        target.write_text(args['code']);changed=True;passed=0
                        result='Файл сохранён'
                    elif action=='run_tests':
                        result,passed=run(path)
                        print('TEST',passed,result[-140:].strip())
                    else:result='Неизвестный вызов'
                    messages.append(dict(role='tool',tool_call_id=tc['id'],content=result))
            else:raise RuntimeError('trajectory did not finish')
            (work/f'{p}{sid}{turn}.json').write_text(json.dumps(messages))
            shutil.copyfile(target,work/f'{p}{sid}{turn}.py')
    (work/'done').touch()
if __name__=='__main__':play(sys.argv[1])
