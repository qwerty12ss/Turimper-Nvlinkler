from PIL import Image,ImageDraw,ImageFont
import csv
rows=list(csv.DictReader(open('data/six.csv')))
keys=[(k,t) for k in ('256','512') for t in ('guide','print','scene')]
lookup={(r['k'],r['task'],r['phase']):r for r in rows}
assert len(lookup)==len(rows)==12
a,b=[[lookup[k,t,p] for k,t in keys] for p in ('cold','warm')]
q={(r['k'],r['task']):r for r in csv.DictReader(open('data/quality.csv'))}
assert all(x['generated']==y['generated'] and x['cached']=='0' and int(y['cached'])>0 and y['exact_ids']=='True' for x,y in zip(a,b))
ink='#132f43'; teal='#00695e'; paper='#ffffff'; light='#eff4f7'
im=Image.new('RGB',(2800,2790),paper);d=ImageDraw.Draw(im)
def rect(x,y,w,h,c):d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def text(x,y,s,size=21,c=ink,bold=False,anchor='lm',width=1340):
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',2*size)
 assert d.textlength(s,font=font)<2*width,s
 d.text((x*2,y*2),s,font=font,fill=c,anchor=anchor)
rect(0,0,1400,154,ink);rect(0,0,10,154,'#36d7ac')
text(42,31,'TURIMPER NVLINKLER     /     SM75     •     2 × RTX 2080 Ti 22 ГиБ     •     NVLink',18,'#8de7cf',True)
text(40,78,'H25  ·  Шесть штатных задач',39,paper,True)
text(42,126,'Qwen4-35B-A3B   /   TP2   /   DFlash2 K7   /   High   ·   17 декабря 2026',21,'#d7e4ea')
rect(32,178,1336,98,ink)
text(51,228,'Показатель',24,paper,True)
for j,k in enumerate(['256К','512К']):
 x=378+495*j
 rect(x,178,495,49,[teal,'#23577b'][j])
 text(x+247,202,k+' токенов',22,paper,True,'mm')
 for i,n in enumerate(['Аудиогид','Типография','Three.js']):text(x+82+165*i,252,n,19,paper,True,'mm',164)
y=276
def section(title):
 global y
 rect(32,y,1336,49,'#dce7ed')
 text(51,y+24,title,20,ink,True)
 y+=49
def row(label,rs,field='',dec=0,scale=1,suffix='',strong=False):
 global y
 rect(32,y,1336,50,'#dbf5ec' if strong else light if y%100<50 else paper)
 text(51,y+25,label,21,teal if strong else ink,strong,width=327)
 for i,r in enumerate(rs):
  s=f'{float(r[field])*scale:,.{dec}f}'.replace(',',' ').replace('.',',')+suffix if field else r
  warn=s=='15 / 16'
  text(460+165*i,y+25,s,22,'#ac450b' if warn else teal if strong else ink,strong or warn,'mm',160)
 for x in (378,873):rect(x,y,1,50,'#c0d0da')
 y+=50
section('01    Ответ и качество')
row('Всего токенов ответа',a,'generated')
row('Из них на рассуждения',a,'reasoning_tokens')
row('Оценка после пересмотра',[q[k]['review']+' / 16' for k in keys])
section('02    Пустой кэш  ·  модель уже загружена')
row('Префил, ток/с',a,'prefill_tps',strong=True)
row('Время префила, с',a,'prefill_s',2)
row('Декод, ток/с',a,'decode_tps',2,strong=True)
row('Время декода, с',a,'decode_s',2)
row('Длительность окна, мс',a,'window_ms',3)
row('Количество окон',a,'windows')
row('Принятие DFlash2',a,'accepted_pct',2,1,' %')
row('Полный запрос, с',a,'wall_s',2)
section('03    Прогретый кэш  ·  повтор того же запроса')
row('TTFT, мс',b,'ttft_s',0,1000,strong=True)
row('Префил остатка, мс',b,'prefill_s',0,1000)
row('До видимого текста, с',b,'visible_stream',2)
row('Декод, ток/с',b,'decode_tps',2)
row('Полный запрос, с',b,'wall_s',2)
text(40,y+37,'TTFT — время до первого токена рассуждений. До видимого текста отсчёт также идёт от отправки запроса.',19,ink,True)
text(40,y+73,'В кэше 260 352 токена на 256К и 523 008 на 512К. На каждую задачу выполнено по одному запросу в каждом режиме.',18)
text(40,y+108,'Все 12 ответов совпали с H15. В типографии на 512К сохранилась ошибка в количестве неупакованных отпечатков.',18)
im.save('H25-six-tasks.png')
