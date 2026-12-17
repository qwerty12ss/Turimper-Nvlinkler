"""Fresh tasks, real code completions, no writes into actual projects."""
from live18 import *
helper='''import unittest
from segment14 import SegmentCache
from extension import *
class Native:
    def tokenize_segment(self,t,allow_special=False):return [1,2,3]
class Tests(unittest.TestCase):
    def setUp(self):
        self.now=0
        self.c=SegmentCache(Native(),ttl=9,clock=lambda:self.now)
        self.t='a'*2048
        self.c.lookup('a',self.t)
        self.one=self.c.size
        self.c.lookup('b',self.t)
        self.c.lookup('a',self.t+'!')
'''
fans='''import unittest
from fan_curve import validate_curve, target_speed
from extension import *
class Tests(unittest.TestCase):
    def setUp(self):
        self.curve=validate_curve([[10,10],[40,40],[70,55]],3)
'''
problems=[
('engine','C','Реализуй в extension.py функцию clear_scope(cache, scope) для SegmentCache. Атомарно удали все записи данного scope, сохрани порядок остальных, обнови размер и верни количество удалённых.',helper+'''
    def test_isolation(self):
        self.assertEqual(clear_scope(self.c,'a'),2)
        self.assertEqual(list(self.c.mem),[('b',self.t)])
        self.assertEqual(self.c.size,self.one)
        self.assertTrue(self.c.lookup('b',self.t)[1])
    def test_empty(self):
        self.assertEqual(clear_scope(self.c,'not present'),0)
        self.assertEqual(len(self.c.mem),3)
    def test_twice(self):
        clear_scope(self.c,'a')
        self.assertEqual(clear_scope(self.c,'a'),0)
        self.assertEqual(clear_scope(self.c,'b'),1)
        self.assertFalse(self.c.size)
'''),
('dashboard','C','Реализуй в extension.py функцию sample_curve(curve, temperatures, **kwargs). На входе любой итерируемый набор температур. Верни список пар (температура, рекомендуемая скорость) в том же порядке с учётом всех штатных параметров target_speed.',fans+'''
    def test_iter(self):
        self.assertEqual(sample_curve(self.curve,iter([90,25,10,25])),[(90,100),(25,28),(10,13),(25,28)])
    def test_kwargs(self):
        self.assertEqual(sample_curve(self.curve,[10,40,90],minimum=14,maximum=60),[(10,14),(40,43),(90,60)])
        self.assertEqual(sample_curve(self.curve,[25],thermal=True),[(25,100)])
    def test_bad(self):
        self.assertRaises(ValueError,sample_curve,self.curve,[float('nan')])
        self.assertEqual(sample_curve(self.curve,()),[])
'''),
('engine','D','Добавь в extension.py функцию scope_sizes(cache) для SegmentCache. Под блокировкой сделай снимок занятых байтов по scope как dict. Удали просроченные записи по обычным правилам. Сохрани порядок LRU и время оставшихся записей. Не включай в отчёт текст и токены.',helper+'''
    def test_group(self):
        before=list(self.c.mem.items())
        self.assertEqual(scope_sizes(self.c),{'a':self.c.size-self.one,'b':self.one})
        self.assertEqual(before,list(self.c.mem.items()))
    def test_expired(self):
        self.now=8
        self.c.lookup('b',self.t)
        self.now=9
        self.assertEqual(scope_sizes(self.c),{'b':self.one})
        self.assertEqual(self.c.size,self.one)
        self.now=17
        self.assertEqual(scope_sizes(self.c),{})
'''),
('dashboard','D','Для сравнения двух профилей напиши в extension.py функцию changed_points(old, new, temperatures, **kwargs). Возвращай список троек (температура, старая скорость, новая скорость) только для изменившихся скоростей в исходном порядке. Источник данных может быть генератором, параметры соответствуют target_speed.',fans+'''
    def test_compare(self):
        new=validate_curve([[10,10],[40,60],[70,70]],3)
        self.assertEqual(changed_points(self.curve,new,iter([40,90,25,10,40])),[(40,43,63),(25,28,38),(40,43,63)])
        self.assertEqual(changed_points(self.curve,new,[10,40,90],maximum=40),[])
        self.assertEqual(changed_points(self.curve,new,[40,90],thermal=True),[])
    def test_empty(self):
        self.assertEqual(changed_points(self.curve,self.curve,[30,60]),[])
        self.assertEqual(changed_points(self.curve,self.curve,iter([])),[])
''')]
def validate(name):
    client=Agent(os.getenv('H19_ARM','H15'),name)
    work=raw/name
    work.mkdir()
    idx=0
    tools2=[schema('write_file','Создать или заменить extension.py',code='Полный исполняемый код модуля Python'),schema('run_tests','Запуск проверок unittest для extension.py')]
    for p,sid,goal,tests in problems:
        path=work/(p+sid)
        path.mkdir()
        src=path/sources[p].name
        shutil.copyfile(sources[p],src)
        (path/'test_regression.py').write_text(tests)
        messages=[dict(role='system',content='Ты работаешь в Python-проекте. Реши задачу на практике через инструменты. Вызови один инструмент за шаг. Запусти тесты до отчёта. Если они упадут, исправь и повтори. В конце сообщи по-русски о реализации и результате проверок.'),
            dict(role='user',content=goal+'\nИсходный модуль '+src.name+' доступен для импорта.\n'+src.read_text())]
        ok=0
        for _ in range(10):
            req=dict(messages=list(messages),tools=tools2,tool_choice='auto')
            row,reply=client.call(idx,p,sid,req)
            with (work/'requests.jsonl').open('a') as f:f.write(json.dumps(dict(idx=idx,p=p,s=sid,turn=0,task=req,row=row))+'\n')
            idx+=1
            messages.append(reply)
            if not reply.get('tool_calls'):
                print('DONE',p,sid,ok)
                assert ok and reply.get('content')
                break
            for tc in reply['tool_calls']:
                fn=tc['function'];action=fn['name']
                if action=='write_file':
                    (path/'extension.py').write_text(json.loads(fn['arguments'])['code'])
                    result='Сохранено';ok=0
                elif action=='run_tests':
                    result,ok=run(path)
                    print('TEST',ok,result[-100:].strip())
                else:result='Нет такого инструмента'
                messages.append(dict(role='tool',tool_call_id=tc['id'],content=result))
        else:raise RuntimeError('trajectory did not finish')
        (work/f'{p}{sid}.json').write_text(json.dumps(messages))
    (work/'done').touch()
if __name__=='__main__':validate(sys.argv[1])
