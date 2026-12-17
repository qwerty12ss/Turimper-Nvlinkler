from pathlib import Path
import json,csv
def read(n):
 return [{k:float(v) for k,v in x.items()} for x in csv.DictReader(open('data/'+n+'-summary.csv'))]
db={n:read(f) for n,f in zip('obiqt',('oracle','bounds','interval','k8','multi6'))}
html="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QSA · Реальные ключи на RTX 2080 Ti</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:26px 18px;max-width:970px;background:#f4f4ef;color:#192f34;font:16px/1.5 system-ui,sans-serif}
h1{font-size:clamp(25px,4vw,36px);line-height:1.13;margin:13px 0}h2{font-size:21px;margin:0 0 14px}small,.note{color:#486266;font-size:14px}
section{background:white;border:1px solid #dfe4df;padding:20px;margin-top:16px;border-radius:12px}
form{display:flex;flex-wrap:wrap;gap:14px 28px}select{font:inherit;margin-left:10px;border:1px solid #799994;color:#102e33;border-radius:7px;background:#fff;padding:6px 12px}
.row{display:grid;grid-template-columns: minmax(185px,3fr) 4fr 95px;align-items:center;margin:10px 0;gap:10px;font-size:15px}
.track{height:13px;background:#edf1ef;border-radius:3px;overflow:hidden}.track div{height:100%;background:#286d69}
b{font-variant-numeric:tabular-nums;text-align:right}.orange{color:#a63d12}
@media(max-width:600px){.row{grid-template-columns:1fr 90px}.track{grid-row:2;grid-column:1/3}.row{gap:4px}section{padding:14px}}
</style>
<small>RTX 2080 Ti · SM75 · 16 декабря 2026 года</small>
<h1>Сколько ключей можно не читать?</h1>
<p>Один запрос с изображением на каждой длине. Восьми строкам дерева нужен общий блок, если хотя бы одной из них нужен хотя бы один ключ.</p>
<form><label>Контекст<select id="ctx"><option>128</option><option>256</option><option selected>512</option></select> К</label>
<label>Ключей в группе<select id="size"><option selected>16</option><option>64</option></select></label>
<label>Координат PCA<select id="dims"><option>16</option><option>32</option><option selected>64</option></select></label></form>
<section><h2>Доля групп, которые можно исключить</h2><div id="skip"></div>
<p class="note">Первые две полосы показывают предел после чтения всех ключей. Для PCA дан даже идеальный общий порог. У 8-битной копии порог получен из нижних оценок на каждой карте. Она использует все 128 координат.</p><div id="bytes"></div></section>
<section><h2>Сколько заняли 10 слоёв QSA, мкс</h2><div id="time"></div>
<p class="note">Здесь размер группы всегда 64. Время фильтра вместе с расчётом оставшихся ключей. Первое окно каждого слоя, один GPU, порог и индекс готовы. У идеальной маски заранее известны местные победители. Меньше лучше.</p><div id="cost"></div></section>
<section><h2>Отдельный замер с 8-битной копией, мкс</h2><div id="k8"></div><p class="note">Группа всегда содержит 16 ключей. Здесь нет RT. Порог бесплатный. В реальной системе его вычисление потребовало бы дополнительного времени.</p></section>
<p class="note">Источники внутри архива — oracle-summary.csv, bounds-summary.csv, interval-summary.csv, multi6-summary.csv и k8-summary.csv. Замеры отдельных ядер не предсказывают время полного запроса.</p>
<script>
const data=DATA;
function draw(){
 const get=id=>document.getElementById(id), k=+get('ctx').value,g=+get('size').value,d=+get('dims').value;
 const o=data.o.find(a=>a.k===k&&a.g===g),b=data.b.find(a=>a.k===k&&a.g===g&&a.D===d),
 i=data.i.find(a=>a.k===k&&a.g===g&&a.bits===8),q=data.q.find(a=>a.k===k),t=data.t.find(a=>a.k===k&&a.D===d);
 const fmt=(n,x=1)=>n.toLocaleString('ru-RU',{maximumFractionDigits:x,minimumFractionDigits:x});
 function rows(id,all,limit,unit){
  get(id).innerHTML=all.map(([s,n,c])=>'<div class="row"><span>'+s+'</span><div class="track"><div style="background:'+(c||'#286d69')+';width:'+n/limit*100+'%"></div></div><b>'+fmt(n,n>0&&n<0.01?5:1)+unit+'</b></div>').join('');
 }
 const hot='#bf532a',a='#6f818e';
 rows('skip',[['Предел с общим порогом',o.global,a],['Предел без обмена',o.local,a],['Центр и радиусы группы',100*b.global_ball/b.blocks],['Отдельная оценка ключа',b.global_key_pct],['8-битная копия',i.skip_pct]],100,' %');
 get('bytes').innerHTML='При чтении копии и оставшихся полных ключей потребуется <b>'+fmt(i.bytes_pct)+' %</b> исходных байтов K. <span class="note">Без учёта записи маски и выбора порога.</span>';
 rows('time',[['Идеальная маска',t.oracle,a],['Прямое ядро qsa19',t.qsa19],['Фильтр TC + QSA',t.tc_score],['Фильтр TC и RT + QSA',t.mix_score,hot],['Фильтр RT + QSA',t.rt_score,hot]],Math.max(t.rt_score,t.mix_score,t.tc_score),'');
 get('cost').innerHTML='Фильтр на RT отдельно занял <b>'+fmt(t.rt)+' мкс</b>. На Tensor Cores он занял <b>'+fmt(t.tc)+' мкс</b>.';
 rows('k8',[['Прямое ядро qsa19',q.qsa19],['Проверка и второй проход',q.both,hot]],Math.max(q.qsa19,q.both),'');
}
document.querySelector('form').addEventListener('change',draw);draw();
</script></html>"""
Path('view.html').write_text(html.replace('=DATA;','='+json.dumps(db)+';'))
