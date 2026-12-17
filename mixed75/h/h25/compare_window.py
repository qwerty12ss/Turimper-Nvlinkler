from PIL import Image,ImageDraw,ImageFont
import csv
read=lambda p:list(csv.DictReader(open(p)))
a={(r['k'],r['task']):r for r in read('../h10/results/medians.csv') if r['tag']=='H10' and r['k']!='128'}
b={(r['k'],r['task']):r for r in read('data/six.csv') if r['phase']=='cold'}
tt={(r['build'],r['k'],r['task']):float(r['ttft_s'])*1000 for r in read('data/ttft-warm.csv')}
tot={r['build']:r for r in read('data/versions.csv') if r['set']=='six'}
assert a.keys()==b.keys() and len(a)==6
for name,rows in [('H10',a),('H25',b)]:
 for r in rows.values():assert abs(float(r['window_ms'])-1000*float(r['decode_s'])/float(r['windows']))<0.00001
 assert abs(float(tot[name]['window_ms'])-1000*sum(float(r['decode_s']) for r in rows.values())/sum(float(r['windows']) for r in rows.values()))<0.00001
im=Image.new('RGB',(3740,1696),'#101721');d=ImageDraw.Draw(im)
white='#f3f6fb';muted='#b8c6d6';mint='#84ebd6'
def box(x,y,w,h,c):d.rectangle((2*x,2*y,2*(x+w),2*(y+h)),fill=c)
def text(x,y,s,z=25,c=white,b=False,anchor='lm',width=1790):
 f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',2*z)
 assert d.textlength(s,font=f)<width*2,s
 d.text((x*2,y*2),s,font=f,anchor=anchor,fill=c)
def fmt(v,n):return f'{float(v):,.{n}f}'.replace(',',' ').replace('.',',')
box(40,34,6,36,mint)
text(65,53,'Qwen4-35B-A3B   ·   H10 и H25',39,white,True)
text(1830,53,'17 декабря 2026',22,muted,False,'rm')
text(40,102,'2 × RTX 2080 Ti 22 ГиБ   ·   NVLink   ·   TP2   ·   DFlash2 K7   ·   6 задач с изображением',23,muted)
box(40,140,1790,105,'#1c2938');box(1105,140,725,105,'#143c40')
text(58,193,'Задача',24,white,True);text(305,193,'Контекст',22,white,True,'mm')
for j,v in enumerate(['H10','H25']):
 x=380+j*725
 text(x+362.5,168,v,28,mint if j else white,True,'mm')
 box(x+14,192,697,1,'#36545e')
 for h,label in enumerate(['Декод','Окно, мс','Префил','TTFT*','Принятие']):
  text(x+72+145*h,219,label,21,mint if j else muted,True,'mm',143)
names={'guide':'Аудиогид','print':'Типография','scene':'Three.js'}
for idx,key in enumerate(list(b)+[None]):
 y=245+idx*69
 last=key is None
 box(40,y,1790,69,'#26384c' if last else '#161f2b' if idx<3 else '#192535')
 box(1105,y,725,69,'#1b4a49' if last else '#143235' if idx<3 else '#17393c')
 box(40,y,1790,1.5 if idx in (3,6) else 1,'#72899e' if idx in (3,6) else '#2c3b4b')
 if last:text(58,y+35,'Все 6 задач',26,white,True)
 else:
  text(58,y+35,names[key[1]],24)
  text(305,y+35,key[0]+'К',24,muted,True,'mm')
 for j,(v,rows) in enumerate([('H10',a),('H25',b)]):
  r=tot[v] if last else rows[key]
  ms=r['ttft_warm_avg_ms'] if last else tt[(v,*key)]
  vals=[fmt(r['decode_tps'],1),fmt(r['window_ms'],3),fmt(r['prefill_tps'],0),fmt(ms,0),fmt(r.get('accept_pct') or r['accepted_pct'],2)+'%']
  for h,val in enumerate(vals):
   text(452+725*j+145*h,y+35,val,24,mint if j else white,j==1 or last,'mm',142)
for x in [380,1105]:box(x,140,1,588,'#39505e')
text(40,761,'Декод и префил — ток/с. Окно — мс. Все три показателя с пустым кэшем.   •   TTFT — мс до первого токена рассуждений с прогретым кэшем.',20,muted)
text(40,802,'* У H10 при замере TTFT записывались логиты, у H25 — нет. Это могло увеличить время H10.',21,muted)
im.save('H10-H25-six-window.png')
