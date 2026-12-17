"""Bundle the local H10 study for reading. External navigation only on click."""
import csv,html,json,re
from pathlib import Path
from markdown_it import MarkdownIt
D=Path(__file__).resolve().parent
docs={'README':'Итоги и очерёдность','system':'Аппаратура и стек','draft':'1–3   Дерево и принятие','replay':'Опыт со словарём','compute':'4–5   MoE и GDN','qsa_tp':'6–7   QSA и NVLink','lm':'8   Выходная проекция','ab':'Протокол A/B','reproduce':'Материалы и код'}
md=MarkdownIt('commonmark',{'html':False}).enable('table')
parts=[]
nav=['<a href="#calc">Калькулятор</a>']
for key,label in docs.items():
    text=(D/(key+'.md')).read_text()
    s=md.render(text)
    for k in docs:
        s=s.replace('href="'+k+'.md"','href="#'+k+'"')
    s=s.replace('href="H10.html"','href="#calc"').replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    s=s.replace('href="https://','target="_blank" rel="noreferrer noopener" href="https://')
    items=[]
    def anchor(m):
        ix=key+'-'+str(len(items)+1)
        title=html.unescape(re.sub('<[^>]+>','',m[1]))
        items.append('<a href="#'+ix+'">'+html.escape(title)+'</a>')
        return '<h2 id="'+ix+'">'+m[1]+'</h2>'
    s=re.sub(r'<h2>(.*?)</h2>',anchor,s)
    sub='<details><summary>В этом разделе</summary>'+''.join(items)+'</details>' if len(items)>1 else ''
    nav.append('<a href="#'+key+'">'+label+'</a>'+sub)
    parts.append('<article id="'+key+'">'+s+'<a class="up" href="#calc">↑ К началу</a></article>')
cases=list(csv.DictReader(open(D/'draft_cases.csv')))
assert len(cases)==5
names=['JSON · 128K','Diff · 256K','JSON · 512K','Аудиогид · 131 072','Подпись · 496 112']
data=[[name,int(r['generated'])-1,int(r['windows']),int(r['accepts']),float(r['ms']),int(r['terminal_correction'])] for name,r in zip(names,cases)]
doc="""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H10 · Анализ H9 на двух RTX 2080 Ti</title>
<style>
*{box-sizing:border-box}html{scroll-padding-top:18px}body{margin:0;color:#172e39;background:#f1f5f6;font:16px/1.62 system-ui,-apple-system,Arial,sans-serif}
main{width:min(1480px,100%);margin:auto;display:grid;grid-template-columns:235px minmax(0,1fr);gap:24px;padding:24px}
aside{position:sticky;top:24px;align-self:start;max-height:calc(100vh - 45px);overflow:auto;padding:12px 14px 30px}
aside a,summary{display:block;color:#36525d;margin:8px 0;text-decoration:none}
aside a:hover,summary:hover{color:#006d65}aside>nav>a{font-weight:640;font-size:.96em;margin:19px 0 0}
details a,summary{font-size:.84em}details a{border-left:2px solid #cad7db;padding-left:9px}
summary{cursor:pointer;list-style:inside;display:list-item;color:#60747d}section,article{background:white;border-radius:20px;margin-bottom:24px;padding:clamp(18px,3vw,48px);border:1px solid #dfe7ea;overflow-wrap:anywhere}
h1,h2,h3{line-height:1.24;letter-spacing:-.023em;color:#142e3b}h1{font-size:clamp(1.7rem,2.7vw,2.55rem);margin:0 0 18px}h2{font-size:1.65rem;margin:42px 0 14px}h3{font-size:1.22rem;margin-top:30px}
p,li{max-width:92ch}li{margin:10px 0}article p{margin:15px 0}
a{color:#00695e;text-underline-offset:.18em}code,pre{font: .92em/1.6 ui-monospace,monospace;background:#edf3f4;border-radius:5px;padding:2px 4px}pre{padding:15px;overflow:auto}pre code{padding:0}
.scroll{overflow:auto;margin:22px 0;border:1px solid #dce5e9;border-radius:10px}table{border-collapse:collapse;min-width:100%;font-size:.9em;font-variant-numeric:tabular-nums}td,th{padding:10px 12px;border-bottom:1px solid #e1eaec;vertical-align:top;min-width:78px;overflow-wrap:normal}th{background:#e8f0f3;line-height:1.4;text-align:left}td:first-child{min-width:96px}tbody tr:last-child td{border-bottom:0}tbody tr:hover{background:#f4faf8}
blockquote{border-left:4px solid #068776;padding-left:1em;margin:18px 0;color:#385463}
.badge{font-size:.76em;letter-spacing:.13em;font-weight:720;color:#14746a;text-transform:uppercase}.brand{font-size:1.8rem;letter-spacing:-.05em;font-weight:800;line-height:1.3}
.fine{font-size:.88em;color:#4e6873}.up{display:inline-block;margin:12px 0 0;font-size:.92em}.control{display:grid;grid-template-columns:1fr 1fr;gap:12px 30px;background:#edf5f4;border-radius:12px;padding:17px 20px;margin:22px 0}label{font-weight:600;display:block;font-size:.94rem}input[type=range]{width:100%;accent-color:#00766a;cursor:pointer;margin:14px 0 0}output{color:#006b5d;float:right;font-variant-numeric:tabular-nums}button{font:inherit;font-size:.9em;border-radius:20px;padding:5px 13px;border:1px solid #88a6af;color:#254654;background:white;cursor:pointer}button:hover{background:#e0eded}
.plot{min-width:585px;padding-top:10px}.r{display:grid;grid-template-columns:158px 1fr 122px 83px;gap:12px;align-items:center;font-size:.88rem;margin:13px 0;font-variant-numeric:tabular-nums}.r b{text-align:right;font-size:.95rem}.r strong{color:#08746a}.r span:last-child{text-align:right}.strip{height:25px;position:relative;background:#f0f4f6}.strip i{display:block;height:10px;border-radius:1px;background:#8fa4b1}.strip i+i{margin-top:4px;background:#008576}.strip:after{content:'';position:absolute;top:-3px;bottom:-3px;left:var(--target);border-right:2px dashed #bb6721}.chart{overflow:auto}.choice{display:flex;flex-wrap:wrap;gap:6px}
@media(max-width:900px){main{grid-template-columns:1fr;padding:10px;gap:8px}aside{position:static;max-height:none;padding:9px}aside .brand,aside .fine,details{display:none}aside>nav{display:flex;gap:14px;overflow:auto}aside>nav>a{white-space:nowrap;margin:0}article,section{border-radius:11px}body{font-size:15px}.control{grid-template-columns:1fr}td,th{padding:8px}}
@media print{body,main{background:white;display:block;font-size:10pt}aside,button,.up,input{display:none}section,article{padding:0;border:none;page-break-after:always}h2,h3,tr{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}table{font-size:8pt;table-layout:fixed;width:100%}td,th{min-width:0;padding:4px;overflow-wrap:anywhere}pre{white-space:pre-wrap}}
</style></head>
<body><main><aside><div class="badge">15.12.2026 · SM75</div><div class="brand">H9 → H10</div>
<div class="fine">Qwen4 · 2 × 22 ГиБ</div><nav>_NAV_</nav></aside><div>
<section id="calc"><div class="badge">Исследование · TP2 · NVLink</div><h1>Цена окна и принятие K7</h1>
<p>Серые полосы показывают замеры H9. Зелёные — расчёт при заданной экономии времени и изменении принятия. Пунктир отмечает 240 ток/с. Новая сборка на GPU пока не измерялась.</p>
<div class="control">
<label>Экономия на окне <output id="ms" for="saving"></output><input type="range" min="-1" max="3" step=".05" value="1" id="saving"></label>
<label>Изменение принятия <output id="pp" for="accept"></output><input type="range" min="-5" max="28" step=".1" value="2" id="accept"></label>
</div>
<div class="choice"><button data-v="0,0">Исходная H9</button><button data-v="0.5,2">−0,5 мс и +2 п.п.</button><button data-v="1,2">−1 мс и +2 п.п.</button><button data-v="1,3">−1 мс и +3 п.п.</button></div>
<div class="chart"><div id="rows" class="plot"></div></div><p class="fine" id="hint" aria-live="polite"></p>
<p class="fine">Модель сохраняет среднюю поправку последнего окна. В правой колонке — максимально допустимое целое число окон для цели 240 ток/с при выбранной длительности. Рост принятия влияет на скорость, но не меняет этот лимит.</p>
</section>
_PARTS_</div></main>
<script>
const data=_DATA_;
const get=id=>document.getElementById(id);
const fmt=(x,n=1)=>x.toFixed(n).replace('.',',');
function render(){
 let s=Number(get('saving').value), a=Number(get('accept').value);
 get('ms').textContent=fmt(s,2)+' мс';
 get('pp').textContent=(a>0?'+':'')+fmt(a)+' п.п.';
 let vals=data.map(([label,n,w,acc,t,e])=>({label,x:1000*n/w/t,y:1000*(n/w+.07*a)/(t-s),lim:Math.floor(n*1000/(240*(t-s))),w,t}));
 let span=Math.max(300,Math.ceil(Math.max(...vals.map(v=>v.y))/20)*20);
 get('rows').style.setProperty('--target',(240/span*100)+'%');
 get('rows').innerHTML='<div class="r fine"><span>Вход</span><span>H9 и сценарий</span><b>ток/с</b><span>Окон ≤</span></div>'+vals.map(v=>'<div class="r"><span>'+v.label+'</span><div class="strip"><i style="width:'+100*v.x/span+'%"></i><i style="width:'+100*v.y/span+'%"></i></div><b>'+fmt(v.x)+' / <strong>'+fmt(v.y)+'</strong></b><span>'+v.lim+'</span></div>').join('');
 let j=vals[2];
 get('hint').textContent='JSON 512K при окне '+fmt(j.t-s,3)+' мс. Для 240 ток/с предел по числу окон равен '+j.lim+', исходное число — '+j.w+'. Расчёт даёт '+fmt(j.y,2)+' ток/с.';
}
for(let id of ['saving','accept'])get(id).addEventListener('input',render);
document.querySelectorAll('button[data-v]').forEach(b=>b.onclick=()=>{let pair=b.dataset.v.split(',');get('saving').value=pair[0];get('accept').value=pair[1];render()});
render();
</script></body></html>"""
(D/'H10.html').write_text(doc.replace('_NAV_',''.join(nav)).replace('_PARTS_',''.join(parts)).replace('_DATA_',json.dumps(data,ensure_ascii=False)))
print('Built H10.html',len(parts),'chapters')
