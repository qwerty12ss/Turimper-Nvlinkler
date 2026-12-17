import csv,html
from pathlib import Path
F=Path(__file__).parent
def read(n):return list(csv.DictReader((F/n).open()))
s=read('data/summary.csv');c=read('data/comparisons.csv');q=read('quality.csv')
assert len(q)==6 and len(c)==12
def f(n,prec=2):return f'{float(n):.{prec}f}'.replace('.',',')
def change(a,b):return f(100*(float(b)/float(a)-1),1)
names={'guide':'Аудиогид','print':'Типография','scene':'Three.js'}
def table(columns,rows):
 return '<div><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
out="""<!doctype html><html lang="ru"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Turimper Nvlinkler · H25</title><style>
body{background:#f4f6f7;color:#152939;font:16px/1.53 system-ui;margin:auto;max-width:1120px;padding:4vw}h1{font-size:clamp(32px,5vw,56px);line-height:1.04;letter-spacing:-.04em;margin:20px 0}h2{font-size:24px;margin:36px 0 10px}small{font-size:14px;color:#496377}p{max-width:920px}div{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;background:white;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #d5e0e5}td:first-child,th:first-child{text-align:left}th{background:#183747;color:white;font-weight:500}td:nth-child(4){font-weight:680;color:#046356}section{display:flex;flex-wrap:wrap;gap:12px}article{padding:18px;background:#dcefea;flex:1;min-width:220px;border-radius:10px}strong{font-size:29px;display:block;color:#005a50}footer{margin-top:32px;border-top:1px solid #9bb9be;padding-top:15px}@media print{body{padding:0}table{font-size:10px}td,th{padding:5px}h2{break-after:avoid}div{break-inside:avoid}}</style>
<small>17 ДЕКАБРЯ 2026 · SM75 · TP2 · NVLINK</small><h1>Turimper Nvlinkler · H25</h1>
<p>Qwen4-35B-A3B на двух RTX 2080 Ti по 22 ГиБ. Шесть задач, по одному полному ответу с пустым и прогретым кэшем. Сравнение с архивными замерами H15 от 16 декабря на этой же паре.</p><section>"""
for phase,title in [('cold','Холодный кэш'),('warm','Прогретый кэш')]:
 a,b=[r for r in s if r['phase']==phase and r['k']=='all']
 out+=f"<article>{title} · все шесть<strong>{f(b['wall_s'],1)} с</strong>H15 — {f(a['wall_s'],1)} с · {change(a['wall_s'],b['wall_s'])}%</article>"
out+=f"""<article>Декод с прогретым кэшем<strong>{f(b['decode_tps'])} ток/с</strong>H15 — {f(a['decode_tps'])} ток/с · +{change(a['decode_tps'],b['decode_tps'])}%</article></section>"""
for phase,title in [('warm','Первый токен с прогретым кэшем'),('cold','Холодный запрос')]:
 out+='<h2>'+title+'</h2>'
 out+=table(['Задача','Ответ, ток.','H15, с','H25, с','Экономия, с','TTFT, с' if phase=='warm' else 'Первый токен без APC, с','До текста, с','Декод, ток/с','К H15'],[[r['k']+'К · '+names[r['task']],r['generated'],f(r['baseline_s']),f(r['wall_s']),f(r['saved_s']),f(r['ttft_s']),f(r['first_text_s']),f(r['decode_tps']),('+' if float(r['gain_pct'])>0 else '')+f(r['gain_pct'],1)+'%'] for r in c if r['phase']==phase])
out+='<p>TTFT измеряет время до первого токена, включая рассуждения. «До текста» показывает время до первого видимого фрагмента ответа. Последний столбец сравнивает скорость декода.</p><h2>Суммы и средние</h2>'
out+=table(['Кэш','Сборка','Префил, с','Декод, с','Ток/с','Средний TTFT, с','Окон','Окно, мс','Принятие'],[['Пустой' if r['phase']=='cold' else 'APC',r['build'],f(r['prefill_s']),f(r['decode_s']),f(r['decode_tps']),f(r['ttft_avg']),int(float(r['windows'])),f(r['window_ms'],3),f(r['accept_pct'])+'%'] for r in s if r['k']=='all'])
vs=read('data/vs-H19.csv')
split=[]
for phase in ('cold','warm'):
 group=[r for r in vs if r['phase']==phase]
 for build in ('H19','H25'):
  total=lambda k:sum(float(r[build+'_'+k]) for r in group)
  split.append(['Пустой' if phase=='cold' else 'APC',build,f(total('wall_s')),f(total('prefill_s')),f(total('decode_s')),f((total('generated')-len(group))/total('decode_s')),int(total('windows'))])
out+='<h2>Что изменилось относительно H19</h2><p>Архив H19 уже включает лёгкую адаптацию драфтера и ускорение окна H18. Сравнение с ним показывает дополнительный эффект объединённой сборки. Тесты H19 проводились отдельно 16 декабря.</p>'
out+=table(['Кэш','Сборка','Запросы, с','Префил, с','Декод, с','Ток/с','Окон'],split)
out+='<h2>Задержка при повторе</h2><p>Первый токен рассуждений с прогретым кэшем в H25 пришёл в среднем через 978 мс против 881 мс у H19. Из дополнительных 97 мс примерно 75 мс приходится на префил оставшейся части запроса. Для 512К политика H20 оставляет обработку 1 280 токенов на H17. Счётчики отдельных ядер в этих прогонах были выключены.</p>'
out+='<h2>Качество</h2><p>Все 12 ответов совпали с H15 по тексту и последовательности токенов. Штатная проверка каждого из шести разных ответов дала те же оценки, что и у H15. В типографии на 512К поле unpacked содержит 4 875 вместо 19 (249 − 230).</p>'
out+=table(['Задача','Строго','После пересмотра','Оставшиеся ошибки'],[[r['k']+'К · '+names[r['task']],r['raw']+'/16',r['review']+'/16',r['review_failed'] or '—'] for r in q])
out+="""<h2>Что вошло в H25</h2><p>Для префила использованы H17 и H20 с выбором по длине необработанного хвоста и исправлением регистрации из H23. Граф V включает ускорения окна H18–H20, обмен QSA по NVLink, GDN K4 и объединение общего эксперта J1. Драфтер DFlash2 K7 использует лёгкую адаптацию H19 с маской 11. Глубокое обучение H22 осталось в отдельной ветке.</p>
<footer>Входы по 262 144 и 524 288 токенов с изображением на 1 024 токена. High, жадный декод до естественной остановки. Скорость равна сумме токенов без первого в каждом ответе, делённой на суммарное время декода. Холодный запрос идёт в уже запущенную модель. У повторов в кэше 260 352 и 523 008 токенов. Сравнение разных сессий по одному прогону на режим не устанавливает статистическую значимость малых отличий.</footer></html>"""
(F/'H25.html').write_text(out)
