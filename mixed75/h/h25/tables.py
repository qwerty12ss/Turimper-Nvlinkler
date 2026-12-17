from PIL import Image,ImageDraw,ImageFont
import csv,math
from pathlib import Path
base=Path('..')
read=lambda p:list(csv.DictReader(open(p)))
rows=[]
for r in read(base/'h10/results/medians.csv'):
 if r['tag'] in ('H10','H-strict') and r['k'] in ('256','512'):rows.append(dict(r,build=r['tag']))
for r in read('data/measurements.csv')+read('data/h20-draft-six.csv'):
 if r['phase']=='cold':rows.append(dict(r,build=r.get('build') or r['engine'],offered=r['proposed']))
warm=read("data/ttft-warm.csv")
names=['H5','H10-strict','H-strict','H10','H15','H20','H25']
def metrics(name,k):
 a=[r for r in rows if r['build']==name and (not k or r['k']==str(k))]
 if not a:return [None]*5
 assert len(a)==(3 if k else 6) and len({(r['task'],r['k']) for r in a})==len(a)
 s=lambda key:sum(float(r[key]) for r in a)
 b=[float(r['ttft_s']) for r in warm if r['build']==name and (not k or r['k']==str(k))]
 assert not b or len(b)==len(a)
 return [(s('generated')-len(a))/s('decode_s'),1000*s('decode_s')/s('windows'),s('prompt')/s('prefill_s'),sum(b)*1000/len(b) if b else None,100*s('accepted')/s('offered')]
def fmt(i,v):
 if v is None:return '—'
 return f'{v:,.{[2,3,0,0,2][i]}f}'.replace(',',' ').replace('.',',')+(' %' if i==4 else '')
with open('data/versions.csv','w') as o:
 w=csv.writer(o);w.writerow(['set','build','decode_tps','window_ms','prefill_tps','ttft_warm_avg_ms','accept_pct'])
 for k in (0,256,512):
  for n in names:w.writerow([k or 'six',n,*metrics(n,k)])
print([(n,metrics(n,0)) for n in names])
ink='#142c40';teal='#00695e';slate='#445f73';white='#ffffff';pale='#def5ed';neutral='#eff4f7'
def canvas(w,h):
 global im,g,W
 W=w;im=Image.new('RGB',(2*w,2*h),white);g=ImageDraw.Draw(im)
def rect(x,y,w,h,color):g.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=color)
def txt(x,y,s,size=22,color=ink,bold=False,anchor='lm'):
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',size*2)
 box=g.textbbox((x*2,y*2),s,font=font,anchor=anchor)
 assert box[0]>=0 and box[2]<=W*2-12,(s,box)
 g.text((x*2,y*2),s,font=font,anchor=anchor,fill=color)
def save(n):
 im.save(n+'.png')
def header(title,desc):
 rect(0,0,W,148,ink);rect(0,0,9,148,'#2fd6af')
 txt(42,30,'TURIMPER NVLINKLER     /     SM75     •     2 × RTX 2080 Ti 22 ГиБ     •     NVLink',17,'#90efda',True)
 txt(40,76,title,37,white,True);txt(42,121,desc,19,'#d1e2eb')
canvas(1300,1610)
header('Скорость на шести штатных задачах','Аудиогид, типография и Three.js  ·  256К и 512К  ·  TTFT с прогретым кэшем')
xs=[50,415,605,829,1001,1243]
for j,k in enumerate([0,256,512]):
 y=170+410*j
 rect(32,y,W-64,55,ink)
 txt(xs[0],y+27,['Все 6 задач','256К  /  3 задачи','512К  /  3 задачи'][j],20,white,True)
 for x,label in zip(xs[1:],['Декод, ток/с','Окно, мс','Префил, ток/с','TTFT, мс','Принятие']):txt(x,y+27,label,19,white,True,'rm')
 for l,n in enumerate(names):
  top=y+55+l*47;hot=n=='H25';color=teal if hot else slate if l<2 else ink
  rect(32,top,W-64,47,pale if hot else neutral if l%2==0 else white)
  txt(xs[0],top+23,n,22,color,True)
  for i,v in enumerate(metrics(n,k)):txt(xs[i+1],top+23,fmt(i,v)+("*" if n=="H10" and i==3 else ""),22,color,hot,'rm')
for i,line in enumerate(['TTFT — среднее до первого токена рассуждений с прогретым кэшем. Остальные метрики — холодный запрос.',
 '* У H10 тёплый повтор с записью логитов. Сравнение TTFT с обычным режимом ограничено.',
 '—   Нет замеров в этом режиме. У H5 иные задачи. H10 и H-strict — разные версии.',
 'H20 — H20-draft. У H10 для холодных запросов взяты медианы трёх запусков по задаче.',
 'Окно — время декода / число окон. Принятие — доля принятых предложений DFlash2.']):
 txt(42,1410+36*i,line,18,slate,i==1)
save('Turimper-H5-H25')
canvas(1120,690)
header('H10, H-strict и H25','Шесть задач  ·  256К + 512К  ·  TTFT с прогретым кэшем  ·  Qwen4-35B-A3B')
rect(32,174,1056,57,ink);txt(52,202,'Метрика',21,white,True)
cols=[('H10-strict',488),('H-strict',686),('H10',851),('H25',1063)]
for n,x in cols:txt(x,202,n,21,'#92f3d9' if n=='H25' else white,True,'rm')
for i,label in enumerate(['Декод, ток/с','Окно, мс','Префил, ток/с','TTFT, мс','Принятие']):
 y=231+i*58
 rect(32,y,1056,58,neutral if not i%2 else white);rect(885,y,203,58,pale)
 txt(52,y+29,label,22,ink,True)
 for n,x in cols:txt(x,y+29,fmt(i,metrics(n,0)[i])+("*" if n=="H10" and i==3 else ""),24,teal if n=='H25' else ink,n=='H25','rm')
txt(38,555,'TTFT — до первого токена рассуждений с прогретым кэшем, в среднем по шести задачам.',18,slate)
txt(38,591,'* У H10 тёплый повтор с записью логитов. Остальные показатели — холодный запрос.',18,slate,True)
txt(38,627,'—   Нет замера в этом режиме. В архиве H10 и H-strict — разные сборки.',18,slate)
save('Turimper-H10-H25')
