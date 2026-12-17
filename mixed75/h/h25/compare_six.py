from PIL import Image,ImageDraw,ImageFont
import csv
read=lambda p:list(csv.DictReader(open(p)))
a={(r['k'],r['task']):r for r in read('../h10/results/medians.csv') if r['tag']=='H10' and r['k']!='128'}
b={(r['k'],r['task']):r for r in read('data/six.csv') if r['phase']=='cold'}
tt={(r['build'],r['k'],r['task']):float(r['ttft_s'])*1000 for r in read('data/ttft-warm.csv')}
tot={r['build']:r for r in read('data/versions.csv') if r['set']=='six'}
assert a.keys()==b.keys() and len(a)==6
im=Image.new('RGB',(3160,1696),'#101721');d=ImageDraw.Draw(im)
white='#f3f6fb';muted='#b8c6d6';mint='#84ebd6'
def box(x,y,w,h,c):d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def text(x,y,s,z=25,c=white,b=False,anchor='lm',width=1500):
 f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',2*z)
 assert d.textlength(s,font=f)<width*2,s
 d.text((x*2,y*2),s,font=f,anchor=anchor,fill=c)
def fmt(v,n):return f'{float(v):,.{n}f}'.replace(',',' ').replace('.',',')
box(40,34,6,36,mint)
text(65,53,'Qwen4-35B-A3B   ·   H10 и H25',39,white,True)
text(1540,53,'17 декабря 2026',22,muted,False,'rm')
text(40,102,'2 × RTX 2080 Ti 22 ГиБ   ·   NVLink   ·   TP2   ·   DFlash2 K7   ·   6 задач с изображением',23,muted)
box(40,140,1500,105,'#1c2938');box(960,140,580,105,'#143c40')
text(58,193,'Задача',24,white,True);text(305,193,'Контекст',22,white,True,'mm')
for j,v in enumerate(['H10','H25']):
 x=380+j*580
 text(x+290,168,v,28,mint if j else white,True,'mm')
 box(x+14,192,552,1,'#36545e')
 for h,label in enumerate(['Декод','Префил','TTFT*','Принятие']):
  text(x+72+145*h,219,label,21,mint if j else muted,True,'mm',143)
names={'guide':'Аудиогид','print':'Типография','scene':'Three.js'}
for idx,key in enumerate(list(b)+[None]):
 y=245+idx*69
 last=key is None
 box(40,y,1500,69,'#26384c' if last else '#161f2b' if idx<3 else '#192535')
 box(960,y,580,69,'#1b4a49' if last else '#143235' if idx<3 else '#17393c')
 box(40,y,1500,1.5 if idx in (3,6) else 1,'#72899e' if idx in (3,6) else '#2c3b4b')
 if last:text(58,y+35,'Все 6 задач',26,white,True)
 else:
  text(58,y+35,names[key[1]],24)
  text(305,y+35,key[0]+'К',24,muted,True,'mm')
 for j,(v,rows) in enumerate([('H10',a),('H25',b)]):
  r=tot[v] if last else rows[key]
  ms=r['ttft_warm_avg_ms'] if last else tt[(v,*key)]
  vals=[fmt(r['decode_tps'],1),fmt(r['prefill_tps'],0),fmt(ms,0),fmt(r.get('accept_pct') or r['accepted_pct'],2)+'%']
  for h,val in enumerate(vals):
   text(452+580*j+145*h,y+35,val,24,mint if j else white,j==1 or last,'mm',142)
for x in [380,960]:box(x,140,1,588,'#39505e')
text(40,761,'Декод и префил — ток/с, пустой кэш.   •   TTFT — мс до первого токена рассуждений с прогретым кэшем.',21,muted)
text(40,802,'* У H10 при замере TTFT записывались логиты, у H25 — нет. Это могло увеличить время H10.',21,muted)
im.save('H10-H25-six.png')
