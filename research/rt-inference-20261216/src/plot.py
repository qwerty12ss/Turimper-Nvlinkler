"""Generate offline HTML from a measured CUPTI interval for each case."""
import json,csv
from pathlib import Path
d={}
for r in csv.DictReader(open('data/timeline.csv')):
 if r['name'] not in ['fused','R1s','R1p','R1d','N1R','N1Z','N1C'] or int(r['rep'])<5:continue
 d.setdefault(r['capture'],{}).setdefault(r['rep'],{}).setdefault(r['name'],[]).append([r['kernel'],r['stream'],float(r['start_us']),float(r['end_us'])])
Path('timeline.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>W13 → SiLU → W2 на RTX 2080 Ti</title>
<style>body{margin:4vw auto;max-width:1120px;padding:0 20px;font:16px/1.5 system-ui;color:#162338;background:#f7f8fb}h1{font-size:clamp(23px,3vw,34px);line-height:1.15}p{max-width:880px}svg{display:block;width:100%;height:auto}section{overflow-x:auto;border:1px solid #d5dfeb;border-radius:12px;background:white;padding:10px}select,input{font:inherit;vertical-align:middle}label{margin-right:20px;white-space:nowrap}main{min-width:880px}h3{margin:0}b{font-variant-numeric:tabular-nums}#legend{display:flex;flex-wrap:wrap;gap:14px;font-size:14px;margin:17px 0}i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:4px}small{color:#466078}rect.bar:hover{stroke:#000;stroke-width:1.5}</style>
<small>Qwen4-35B-A3B · TP2 · ранг 0 · RTX 2080 Ti · 16 декабря 2026</small>
<h1>Когда лучи успевают до начала W2</h1>
<p>Каждая пара дорожек показывает один измеренный проход двух CUDA-потоков. Начало каждого варианта совмещено с нулём. Наведите указатель на отрезок, чтобы увидеть его границы. Время дано в микросекундах.</p>
<label>Сохранённый вход <select id="cap"><option value="jsonedit-0">128К</option><option selected value="diffedit-0">256К</option><option value="last-0">512К</option></select></label>
<label>Повтор <input id="rep" type="range" min="5" max="32" value="22"> <b id="num"></b> / 32</label>
<div id="legend"></div><section><main><svg viewBox="0 0 1100 502" id="chart"></svg></main></section>
<p>Нижняя дорожка отведена второму потоку. На дорожке OptiX видна длительность запуска ядра вместе с ожиданиями. Счётчик занятости RT-блоков этим способом получить нельзя. Все варианты измерены под CUPTI. Чистые тесты скорости выполнены отдельно.</p>
<script>const d='''+json.dumps(d,separators=(',',':'))+''';
const labels={fused:'Штатная пара',R1s:'25% RT последовательно',R1p:'25% RT с перекрытием',R1d:'Два запуска W13 сразу',N1R:'Один NVFP4 с RT',N1Z:'Тот же с OptiX LUT',N1C:'Тот же с CUDA'};
const color={fused:'#22678d',raw:'#5f8bb0',optix:'#c24717',table:'#926104',W2:'#147762',copy:'#485468',act:'#6e53ad'};
const desc={fused:'W13 с SiLU',raw:'W13 до SiLU',optix:'OptiX с лучами',table:'OptiX с таблицей',W2:'W2',copy:'Параметры',act:'CUDA SiLU'};
const el=id=>document.getElementById(id);el('legend').innerHTML=Object.keys(color).map(x=>'<span><i style="background:'+color[x]+'"></i>'+desc[x]+'</span>').join('');
function show(){
let m=d[el('cap').value][el('rep').value];el('num').textContent=el('rep').value;
let limit=Math.max(140,Math.ceil(Math.max(...Object.values(m).flat().map(x=>x[3]))/20)*20);
let x=t=>225+800*t/limit,s='';
for(let j=0;j<=limit;j+=limit>200?100:20){s+='<path d="M'+x(j)+' 25v465" stroke="#d8e1eb"/><text x="'+x(j)+'" y="16" text-anchor="middle" fill="#466078" font-size="13">'+j+'</text>'}
Object.keys(labels).forEach((key,i)=>{
let row=m[key], y=35+66*i,end=row.at(-1)[3],main=row.at(-1)[1];
s+='<text x="5" y="'+(y+24)+'" font-size="15" fill="#162338">'+labels[key]+'</text><text x="1092" text-anchor="end" y="'+(y+24)+'" font-size="14">'+end.toFixed(2)+'</text>';
for(let [op,id,a,b] of row){if(key==='N1Z'&&op==='optix')op='table';
let dy=y+(id===main?0:22);s+='<rect class="bar" x="'+x(a)+'" width="'+Math.max(.7,x(b)-x(a))+'" y="'+dy+'" height="19" rx="3" fill="'+color[op]+'"><title>'+desc[op]+' · '+a.toFixed(3)+' → '+b.toFixed(3)+' мкс · длительность '+(b-a).toFixed(3)+' мкс</title></rect>';
if(x(b)-x(a)>48)s+='<text pointer-events="none" fill="white" text-anchor="middle" font-size="13" x="'+x((a+b)/2)+'" y="'+(dy+14)+'">'+(b-a).toFixed(1)+'</text>'}
});el('chart').innerHTML=s}
el('cap').onchange=el('rep').oninput=show;show()</script></html>''')
