"""Fresh sequence of mixed engineering actions. Independent disposable working copies."""
from live18 import *
base_tests="""import unittest
from segment14 import SegmentCache
import extension as ext
class Native:
    def tokenize_segment(self,t,allow_special=False):return [ord(t[0]), 5, 6]
class Acceptance(unittest.TestCase):
    def setUp(self):
        self.now=0
        self.c=SegmentCache(Native(),ttl=5,clock=lambda:self.now)
        self.t='z'*2048
        self.c.lookup('one',self.t)
        self.now=1
        self.c.lookup('two',self.t)
        self.c.lookup('one',self.t+'x')
    def test_stats(self):
        old=list(self.c.mem.items())
        data=ext.stats(self.c)
        self.assertEqual(list(data),['one','two'])
        self.assertEqual([x['entries']for x in data.values()],[2,1])
        self.assertEqual(sum(v['bytes'] for v in data.values()),self.c.size)
        data['one']['entries']=0
        self.assertEqual(ext.stats(self.c)['one']['entries'],2)
        self.assertEqual(list(self.c.mem.items()),old)
        self.now=5
        self.assertEqual(list(ext.stats(self.c)),['two','one'])
        self.now=6
        self.assertEqual(ext.stats(self.c),{})
"""
base_more="""
    def test_limit(self):
        self.assertEqual(ext.restrict(self.c,'one',1),1)
        self.assertEqual(list(self.c.mem),[('two',self.t),('one',self.t+'x')])
        self.assertEqual(self.c.size,sum(v[1] for v in self.c.mem.values()))
        self.assertEqual(ext.restrict(self.c,'two',0),1)
        self.assertEqual(ext.restrict(self.c,'two',0),0)
        for x in (True,False,-1,1.5,'1',None):
            with self.assertRaises(ValueError):ext.restrict(self.c,'one',x)
        self.now=7
        self.assertEqual(ext.restrict(self.c,'one',0),0)
        self.assertEqual(self.c.size,0)
"""
fan_tests="""import unittest
from fan_curve import validate_curve, target_speed
import extension as ext
class Acceptance(unittest.TestCase):
    def setUp(self):
        self.c=validate_curve([[10,10],[30,35],[60,45]],1)
    def test_sample(self):
        ts=[11,65,21,30,85,22,22]
        orig=repr(self.c)
        self.assertEqual(ext.sample(self.c,iter(ts),minimum=25,maximum=80),[target_speed(self.c,t,25,80) for t in ts])
        self.assertEqual(ext.sample(self.c,[]),[])
        self.assertEqual(repr(self.c),orig)
        for bad in (None,False,True,'3',float('nan'),float('inf')):
            with self.assertRaises(ValueError):ext.sample(self.c,[bad])
"""
fan_more="""
    def test_ranges(self):
        values=list(range(101))
        speeds=ext.sample(self.c,values)
        intervals=ext.ranges(self.c)
        self.assertEqual(intervals[0][0],0)
        self.assertEqual(intervals[-1][1],100)
        self.assertIsInstance(intervals[0],tuple)
        actual=[]
        prev=-1
        for a,b,v in intervals:
            self.assertEqual(a,len(actual))
            self.assertLessEqual(a,b)
            self.assertGreater(v,prev)
            actual.extend([v]*(b-a+1))
            prev=v
        self.assertEqual(actual,speeds)
"""
cases={
'engine':(base_tests,base_more,[
    'Прочитай исходный модуль. Объясни, какие инварианты по времени и объёму нужно сохранить при добавлении статистики. Пока без изменений.',
    'В extension.py реализуй stats(cache) для SegmentCache. Под блокировкой очисти устаревшие записи штатным методом. Верни новый словарь по scope в порядке первого появления среди живых записей, у каждого целые entries и bytes. Нельзя менять свежесть, содержимое и порядок живых записей. Запусти проверки.',
    'В test_extra.py добавь собственные unittest для статистики. Нужны повторное обращение к ключу, случай пустого кэша и истечение срока на точной временной границе. Используй подмену часов, без сна. Запусти.',
    'Посмотри на текущий код и разберись, может ли сбор статистики увидеть одновременно два состояния одного ключа при конкурентной вставке. Приведи последовательность действий и объясни роль блокировки. Без правок.',
    'Дополни extension.py функцией restrict(cache, scope, count). Под блокировкой сначала штатно очисти протухшие записи, затем оставь для scope не более count самых свежих. Верни число дополнительно удалённых записей этого scope, скорректируй размер. count строго int от 0, иначе ValueError. Остальные scope не трогай. Обязательно сохрани stats и запусти проверки.',
    'Дополни существующие собственные тесты на restrict со смешанными scope, повторным вызовом и нулевым лимитом. Выполни их и подведи итог работы со ссылками на функции.'
]),
'dashboard':(fan_tests,fan_more,[
    'Изучи чистый вычислительный модуль. Опиши поведение на точных границах интервалов, нюансы округления и невалидных данных. Только анализ.',
    'Реализуй в extension.py функцию sample(curve, temperatures, minimum=0, maximum=100). Верни список результатов штатной target_speed в том же порядке с теми же границами. Вход — однопроходный iterable. При температуре, отличной от конечного int или float, в том числе bool, выбрасывай ValueError. Проверь тесты.',
    'Добавь в test_extra.py свой набор unittest для генератора, повтора точки, недопустимых значений и порога тепловой защиты. Выполни.',
    'Продумай как сжать результаты для целых температур от 0 до 100 включительно в интервалы, без ошибок на переходах. Разбери на коротком примере и оцени сложность. Пока без записи.',
    'Сохрани sample и добавь в extension.py функцию ranges(curve). Нужен список кортежей (левая, правая, скорость) для всех целых температур с 0 до 100, обе границы включительны. Соседние равные результаты объедини, скорости получай через sample. Запусти тесты.',
    'Дополни имеющиеся собственные тесты на ranges. Проверь инварианты и эквивалентность развёртки для трёх разных допустимых кривых. Выполни их, сообщи итог и затронутые функции.'
])}
actions=[schema('read_source','Прочитать проект, рабочие файлы и актуальные проверки'),
         schema('write_file','Создать или целиком заменить рабочий файл',name_of_file='extension.py или test_extra.py',code='полный новый исходный код'),
         schema('run_tests','Выполнить доступные unittest')]
def play(name):
    client=Agent(os.getenv('H19_ARM','H15'),name)
    work=raw/name;work.mkdir(mode=0o700)
    idx=0;start=clock()
    answers=[]
    for p,(tests,more,prompts) in cases.items():
        sid='field'
        folder=work/p;folder.mkdir()
        src=folder/sources[p].name
        shutil.copyfile(sources[p],src)
        extra=folder/'test_extra.py'
        ext=folder/'extension.py'
        for f in (extra,ext):f.write_text('')
        messages=[dict(role='system',content=f'Работаешь в копии Python-проекта. Модуль {src.name} доступен для импорта и только чтения. Используй инструменты для доступа к файлам. Рабочие файлы extension.py и test_extra.py. В ходе работы появляются новые приёмочные тесты. После правок обязательно добейся успешных тестов и сообщи результат на русском.')]
        for turn,goal in enumerate(prompts):
            suite=folder/'test_regression.py'
            suite.write_text(tests+(more if turn>=4 else '')+'\nfrom test_extra import *\n')
            messages.append(dict(role='user',content=goal))
            passed=0;writes=[];attempts=0
            kind=['research','implementation','tests','research','implementation','tests'][turn]
            while not (E/'STOP').exists() and not (D/'cancel').exists():
                task=dict(messages=list(messages),tools=actions,tool_choice='auto')
                r,msg=client.call(idx,p,sid,task)
                rec=dict(idx=idx,p=p,s=sid,turn=turn,kind=kind,task=task,row=r)
                with (work/'requests.jsonl').open('a') as out:out.write(json.dumps(rec)+'\n')
                idx+=1
                messages.append(msg)
                if not msg.get('tool_calls'):
                    need='extension.py' if kind=='implementation' else 'test_extra.py'
                    ok=bool(msg.get('content')) and (not writes if kind=='research' else passed>0 and need in writes)
                    answers.append(dict(project=p,turn=turn,kind=kind,passed=passed,writes=len(writes),attempts=attempts,ok=ok))
                    print('field endpoint',answers[-1],flush=True)
                    (folder/f'answer{turn}.txt').write_text(msg.get('content',''))
                    break
                for item in msg['tool_calls']:
                    fn=item['function'];op=fn['name']
                    try:args=json.loads(fn.get('arguments')or '{}')
                    except ValueError:args=None
                    if not isinstance(args,dict):result='Неверный формат JSON'
                    elif op=='read_source':
                        result='\n'.join(f.name+'\n'+f.read_text() for f in [src,ext,extra,suite])
                    elif op=='write_file' and args.get('name_of_file') in ('extension.py','test_extra.py') and isinstance(args.get('code'),str):
                        (folder/args['name_of_file']).write_text(args['code']);writes.append(args['name_of_file']);passed=0
                        result='Записано'
                    elif op=='run_tests':
                        attempts+=1
                        result,passed=run(folder)
                    else:result='Уточни имя файла или инструмента'
                    messages.append(dict(role='tool',tool_call_id=item['id'],content=result))
            else:raise InterruptedError
    import csv
    with (D/'data/field-endpoints.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=answers[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(answers)
    print('field elapsed',clock()-start,'actions',idx,'goals',sum(a['ok']for a in answers),flush=True)
    (work/'done').touch()
if __name__=='__main__':play(sys.argv[1])
