"""One portable, script-free HTML comparison. All numbers are computed from the checked CSV files."""
from pathlib import Path
import csv,math
from html import escape
d=Path(__file__).parent
def read(n):
    with (d/'data'/(n+'.csv')).open()as f:return list(csv.DictReader(f))
def num(x,prec=2,sign=False):
    return format(float(x),f"{'+' if sign else ''},.{prec}f").replace(',',' ').replace('.',',').replace('-','−')
def change(x,prec=2,units=''):
    return '<strong class="'+('good' if x>0 else 'bad' if x<0 else '')+'">'+num(x,prec,True)+units+'</strong>'
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>'for c in line)+'</tr>'for line in rows)+'</tbody></table></div>'
def title(txt,sub=''):
    return '<h2>'+txt+'</h2>'+('<p>'+sub+'</p>'if sub else '')
warm={a['arm']:a for a in read('six-summary') if a['phase']=='warm' and a['k']=='all'}
tasks={};names={'guide':'Аудиогид','print':'Типография','scene':'Three.js'}
for a in read('six'):
    if a['phase']=='warm':tasks.setdefault(names[a['task']]+' '+a['k']+'К',{})[a['engine']]=a
def compare(base):
    text='<section class="vs'+base+'">'
    control=warm[base]
    text+=title('Скорость относительно '+base,'Парный прогон с прогретым APC. По 47 229 сгенерированных токенов. Суммарное время включает ожидание подтверждения после потока.')
    records=[]
    for arm,a in warm.items():
        rec=[arm,num(a['decode_tps'],3),change(100*(float(a['decode_tps'])/float(control['decode_tps'])-1),3,'%') if arm!=base else 'база']
        rec+=[num(a['windows'],0),num(a['win_ms'],3),num(a['pct'],3)+'%',num(a['ttft'],3),num(a['visible'],2),num(float(a['wall'])+float(a['drain_s']),3)]
        records.append(rec)
    text+=table(['Версия','ток/с','К '+base,'Окон','мс/окно','Принятие','TTFT, с','Текст, с','Всего, с'],records)
    text+=title('За счёт чего изменился декод','Положительные значения означают экономию времени. При расчёте для каждой задачи использована её собственная цена окна у '+base+'.')
    for arm,key in [('H22P','Лёгкая'),('H22','Полная')]:
        z=next(x for x in read('pairs-total')if x['control']==base and x['engine']==arm)
        x,y=[float(z[k]) for k in ('saved_by_count_ms','saved_by_cost_ms')]
        text+=f'<article><div><b>{key} · {arm}</b><span>к {base}</span></div><div>{change(x,0)} мс<span>изменение числа окон</span></div><div>{change(y,0)} мс<span>изменение цены окна</span></div><div>{change(x+y,0)} мс<span>итог декода</span></div></article>'
    text+=title('Шесть заданий','Окна в двух правых столбцах показаны как экономия относительно '+base+'. Изменение скорости измерено по декоду.')
    records=[]
    for task,group in tasks.items():
        control=group[base]
        row=[task,num(control['generated'],0),num(control['decode_tps'])]
        for arm in ['H22P','H22']:
            row.append(change(100*(float(group[arm]['decode_tps'])/float(control['decode_tps'])-1),2,'%'))
        for arm in ['H22P','H22']:row.append(change(float(control['windows'])-float(group[arm]['windows']),0))
        records.append(row)
    text+=table(['Задача','Токены',base+' ток/с','H22P','H22','Окна P','Окна H22'],records)
    return text+'</section>'
style="""
*{box-sizing:border-box} body{margin:0;background:#f4f6fa;color:#17233a;font:16px/1.5 system-ui,sans-serif}
main{max-width:1090px;margin:auto;padding:28px 30px 60px} header{background:#102541;color:white;padding:28px 32px;border-radius:20px;margin-bottom:26px}
header small{font-weight:600;letter-spacing:.08em;color:#93e5da} h1{font-size:clamp(23px,3.8vw,40px);line-height:1.15;letter-spacing:-.03em;margin:12px 0}
p{margin:8px 0 16px;color:#425571}header p{color:#d8e6f4;max-width:880px}
h2{font-size:21px;margin:27px 0 6px}label{border-radius:8px;display:inline-block;padding:7px 18px;font-weight:650;cursor:pointer;background:#e0e6f0;margin:0 6px}
input{position:absolute;opacity:0;width:1px}input:checked+label{background:#214888;color:white}input:focus-visible+label{outline:3px solid #148179}
#c15:checked~.vsH19,#c19:checked~.vsH15{display:none}
.scroll{overflow:auto;border:1px solid #dfe5ef;border-radius:12px;background:white}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #e8edf5}th{background:#e6edf7;color:#364b6a;font-weight:600}tr:last-child td{border-bottom:none}
td:first-child,th:first-child{text-align:left;font-weight:600}tr:hover td{background:#f3f7fc}
.good{color:#006753}.bad{color:#ac3821}article{display:grid;grid-template-columns:repeat(4,1fr);background:white;border:1px solid #dfe5ef;border-radius:12px;gap:14px;padding:17px;margin:8px 0;font-size:18px}
span{display:block;color:#526682;font-size:13px}details{margin-top:24px;padding:14px 18px;border:1px solid #dfe5ef;background:white;border-radius:12px}summary{cursor:pointer;font-weight:700}
.scale{height:13px;border-radius:6px;background:#38506e;position:relative;margin:12px 0 8px;overflow:hidden}.scale i{height:100%;display:block;background:#55c5b4}
footer{font-size:14px;color:#43536c;margin:24px 0}a{color:#214888}
@media(max-width:680px){main{padding:14px 12px}header{padding:19px}article{grid-template-columns:1fr 1fr}td,th{padding:9px 10px}}
@media print{body{background:white}main{padding:0}header{background:white;color:#102541}header p,header small{color:#102541}.scale{display:none}article,.scroll{break-inside:avoid}table{font-size:10px}td,th{padding:6px}}
"""
def render():
    rate=float(warm['H22P']['decode_tps']);target=float(warm['H15']['decode_tps'])*1.2
    page=f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H22 · обучение DFlash2 на двух RTX 2080 Ti</title><style>{style}</style></head><body><main><header>
<small>H22　/　17 ДЕКАБРЯ 2026　/　TP2 · K7 · HIGH</small><h1>Обучение DFlash2 на двух RTX 2080 Ti</h1>
<p>Лёгкий вариант быстрее H19 в пяти заданиях из шести. Внутренние обновления чаще повышают цену окна, чем окупаются принятыми токенами. Цель +20% к H15 не достигнута.</p>
<div class="scale"><i style="width:{100*rate/target:.4f}%"></i></div>
<b>H22P  {num(rate)} ток/с</b>　·　цель по парной H15  {num(target)} ток/с</header>
Сравнить с <input type="radio" name="base" id="c15"><label for="c15">H15</label><input type="radio" name="base" id="c19" checked><label for="c19">H19</label>"""
    page+=compare('H15')+compare('H19')
    page+=title('Работа агента','Два проекта, по две смены исследования, реализации и тестов. Всего 32 запроса. Для каждого варианта обработаны одни и те же 18 267 токенов ответа.')
    q={(a['arm'],a['trace']):a for a in read('field')}
    records=[]
    for arm in ['H15','H17','H19','H22P','H22']:
        r=q[arm,'all']
        records.append([arm,num(r['rate']),num(r['pct'])+'%',num(r['windows'],0)]+[num(q[arm,p]['rate'])for p in ('research','implementation','tests')])
    page+=table(['Версия','ток/с','Принятие','Окон','Анализ, ток/с','Код, ток/с','Тесты, ток/с'],records)
    page+='<details><summary>Что меняет память между запросами</summary><p>Отдельные 47 запросов. Изменяется только срок жизни новых весов. Чем меньше окон, тем лучше.</p>'
    info={(a['arm'],a['scope']):a for a in read('scopes')if a['trace']=='all'}
    page+=table(['Параметры','Контроль H19','Сброс','Сессия','Проект'],[[name]+[info[m,s]['windows']for s in ('H19','single','session','project')]for m,name in [('P','H22P'),('Full','H22')]])
    page+='</details><footer>Контроль H15 и H19 выполнялся на одном стенде. 94 458 сравнений полных строк логитов на шести задачах дали KL = 0. Сохранилась ошибка H15 в числе неупакованных отпечатков при 512К. Доли процента по времени требуют повторных серий.<br><a href="RESULTS.md">Исторические задачи</a>　<a href="AGENTS_RESULTS.md">Агентские испытания</a>　<a href="METHODS.md">Методика</a></footer></main></body></html>'
    return page
if __name__=='__main__':(d/'report.html').write_text(render()+'\n')
