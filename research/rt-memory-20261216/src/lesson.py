from pathlib import Path
import csv,json
rows=list(csv.DictReader(open('data/compare.csv')))
Path('lesson.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Когда можно пропустить блок ключей</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:30px 18px 56px;max-width:980px;background:#f3f5f7;color:#152435;font:17px/1.53 system-ui,sans-serif}
article{border:1px solid #d5dee3;border-radius:16px;background:white;padding:clamp(15px,3vw,30px);margin:18px 0}
h1,h2{line-height:1.13;letter-spacing:-.03em}h1{font-size:clamp(29px,5vw,47px);max-width:810px}h2{font-size:26px;margin:6px 0 16px}
small,.small{font-size:14px;color:#42576a}b{font-variant-numeric:tabular-nums}p{max-width:790px}
input[type=range]{accent-color:#086554;width:min(270px,75vw);vertical-align:middle}button,select{font:inherit;border:1px solid #a6b0bd;border-radius:7px;background:white;padding:6px 12px;color:#152435;max-width:100%}button{cursor:pointer}
#plot{min-width:560px}svg{display:block;width:100%;height:auto}.scroll{overflow-x:auto}.panel{padding:10px 15px;border-left:4px solid #076153;background:#edf7f3}label{display:inline-block;margin:4px 12px 4px 0}
.bar{margin:14px 0}.val{background:#e8edf2;border-radius:6px;overflow:hidden;height:15px}.val span{height:15px;display:block}.row{display:flex;justify-content:space-between;gap:12px;font-size:15px}
</style>
<small>Qwen4 · QSA · RTX 2080 Ti · 16 декабря 2026 г.</small>
<h1>Как узнать, что можно не читать</h1>
<p>Представим, что из десяти карточек нужно выбрать четыре с самыми большими числами. В каждой пачке две карточки. На обложке написан диапазон, в который обе точно попадают.</p>
<article><h2>Сначала читаем только обложки</h2>
<p>У пачки А обе оценки не ниже 90. У Б обе не ниже 80. Уже есть четыре карточки с оценками от 80. Значит, всё строго ниже 80 можно отложить.</p>
<div class="scroll"><div id="plot"></div></div>
<label>Верхняя граница Г <b id="lim"></b><br><input id="slider" type="range" min="72" max="99" value="74"></label>
<label><input type="checkbox" id="open"> Показать точные оценки</label> <button id="reset">Сбросить</button>
<p class="panel" id="result"></p>
<p>Передвиньте границу на 80. При равенстве оставляем пачку, чтобы сохранить порядок при ничьей. Сами числа на карточках не меняются. Точность обложки определяет, сколько работы можно избежать.</p>
</article>
<article><h2>Как это устроено в модели</h2>
<p>Карточка — сжатый ключ из 128 чисел, пачка — 64 ключа. Требуется выбрать 512 ключей. Восемь разных пачек содержат ровно 512 ключей. Из их нижних границ можно получить безопасный порог в точной арифметике. Если пачки подобраны плохо, порог падает и экономия уменьшается.</p>
<p>Один блок CUDA обслуживает восемь позиций. Если хоть одна позиция может взять ключ из этой пачки, придётся её прочесть. Для каждой позиции есть до 15 способов объединить четыре головы. Итого до 120 условий.</p>
<p>В новом опыте наклонный треугольник описывает обложку одной пачки. Луч кодирует одно условие. Если луч коснулся треугольника, оставляем пачку. Если все лучи прошли мимо, пачка кандидат на пропуск. Погрешности требуют отдельной гарантии, прежде чем применять отсечение без перепроверки.</p></article>
<article><h2>Сколько занял расчёт на видеокарте</h2>
<p>Медиана по 31 раунду, мкс. Меньше — быстрее. Одна стадия одного слоя, ранг 0, синтетические векторы. Сравните хорошо сгруппированные данные со случайными.</p>
<select id="case"></select><div id="bars"></div><p id="decision" class="panel"></p>
<p class="small">H19, проверка на Tensor Cores и встроенная проверка выполнялись в CUDA Graph. Для RT выбран самый быстрый вариант на данном входе. Матричное умножение для оставшихся блоков во всех вариантах выполняют Tensor Cores.</p></article>
<script>const d='''+json.dumps(rows)+''';
const el=x=>document.getElementById(x);
function plot(){
let hi=Number(el('slider').value),show=el('open').checked;el('lim').textContent=hi;
let v=[['А',90,98,92,96],['Б',80,89,83,87],['В',15,35,20,30],['Г',63,hi,67,72],['Д',75,94,78,88]];
let x=t=>58+5.9*t,s='<svg viewBox="0 0 820 324" role="img" aria-label="Границы оценок для пяти пачек">';let skip=0;
for(let i=0;i<=100;i+=20)s+='<path stroke="#d3dfe4" d="M'+x(i)+' 30v262"/><text x="'+x(i)+'" y="313" text-anchor="middle" fill="#455b6a">'+i+'</text>';
v.forEach(([name,l,h,a,b],i)=>{let y=52+51*i,drop=h<80;skip+=+drop;
s+='<text x="15" y="'+(y+6)+'" font-weight="bold">'+name+'</text><rect x="'+x(l)+'" y="'+(y-12)+'" rx="6" width="'+(x(h)-x(l))+'" height="24" fill="'+(drop?'#ccd5de':'#96d8c6')+'"/><text text-anchor="end" x="'+(x(l)-7)+'" y="'+(y+5)+'">'+l+'</text><text x="'+(x(h)+7)+'" y="'+(y+5)+'">'+h+'</text><text x="688" y="'+(y+6)+'" fill="'+(drop?'#5c6872':'#064d40')+'">'+(drop?'Пропустить':'Прочесть')+'</text>';
if(show)for(let t of [a,b])s+='<circle fill="#213345" cx="'+x(t)+'" cy="'+y+'" r="5"/><text x="'+x(t)+'" y="'+(y+27)+'" text-anchor="middle" font-size="12">'+t+'</text>'});
s+='<path d="M'+x(80)+' 28v266" stroke="#b74012" stroke-dasharray="6 4" stroke-width="2"/><text x="'+x(80)+'" y="20" fill="#a43710" text-anchor="middle">Порог 80</text></svg>';
el('plot').innerHTML=s;el('result').textContent='Пропускаем '+skip+' из 5 пачек. Читаем '+(10-2*skip)+' из 10 карточек. '+(show?'Четыре лучших значения остаются 96, 92, 88 и 87.':'Пачка Д может попасть в четвёрку, её нужно проверить.');
}
const labels={'128Bflat':'128К · сгруппированные','128Brandom':'128К · случайные','256flat':'256К · сгруппированные','256random':'256К · случайные','512flat':'512К · сгруппированные','512flat99':'512К · сгруппированные, запросы похожи','512medium':'512К · слабее группировка','512tight99':'512К · почти одна плоскость, запросы похожи','512random99':'512К · случайные, запросы похожи','512random':'512К · случайные'};
el('case').innerHTML=Object.entries(labels).map(([v,n])=>'<option value="'+v+'">'+n+'</option>').join('');el('case').value='512flat99';
function bench(){let r=d.find(v=>v.case===el('case').value);
let opts=[['Штатный H19',r.GH19_us,'#51677a'],['Лучший RT',r.fast_RT_us,'#c15a24'],['Проверка на Tensor Cores',r.GTC_us,'#3864b0'],['Проверка внутри ядра',r.Ginline_us,'#076153']];
el('bars').innerHTML=opts.map(([title,v,c])=>'<div class="bar"><div class="row"><span>'+title+'</span><b>'+Number(v).toFixed(2).replace('.',',')+' мкс</b></div><div class="val"><span style="width:'+100*v/80+'%;background:'+c+'"></span></div></div>').join('');
el('decision').textContent='RT пропустил '+r.skip_RT+' блоков. Встроенная проверка пропустила '+r.skip_inline+'. Самый быстрый вариант без лучей занял '+Number(r.fast_no_ray_us).toFixed(2).replace('.',',')+' мкс.'}
el('slider').oninput=el('open').onchange=plot;el('reset').onclick=()=>{el('slider').value=74;el('open').checked=false;plot()};el('case').onchange=bench;plot();bench();
</script></html>''')
