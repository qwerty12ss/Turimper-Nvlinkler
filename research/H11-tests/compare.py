"""Summarise measured full requests only. No generated text in tables."""
from pathlib import Path
import csv,statistics as st,math
from PIL import Image,ImageDraw,ImageFont
base=Path(__file__).parent
rows={(i['tag'],int(i['k'])):i for i in csv.DictReader(open(base/'e2e.csv'))}
cold=list(csv.DictReader(open(base/'cold.csv')))
def value(tag,k,x):return float(rows[tag,k][x])
def array(tag,k,x):return [float(i[x]) for i in cold if i['tag']==tag and int(i['k'])==k]
def fmt(v,n=1,sign=False):
    return (('+' if sign and v>0 else '')+f'{v:,.{n}f}').replace(',',' ').replace('.',',').replace('-','−')
pairs=[('H10','STATIC'),('STATIC','A2'),('H10','A2'),('H10','H11K'),('H10','F0'),('F0','F1'),('F0','F2'),('F0','F4'),('F0','R4')]
def pairs_for(ref,new):
    for k in (128,256,512):
        if (ref,k) not in rows or (new,k) not in rows:continue
        row=dict(k=k,base=ref,variant=new)
        for tag,lbl in [(ref,'baseline'),(new,'candidate')]:
            row[lbl+'_n']=int(rows[tag,k]['n'])
        for col in ('prefill_tps','decode_tps','window_ms','accepted_pct','ttft_s','wall_s'):
            a,b=value(ref,k,col),value(new,k,col)
            row['delta_'+col+('_pp' if col=='accepted_pct' else '_percent')]=(b-a if col=='accepted_pct' else 100*(b/a-1))
            row['delta_'+col]=b-a
            row['all_faster_'+col]=max(array(new,k,col))<min(array(ref,k,col)) if col in ('window_ms','wall_s','ttft_s') else min(array(new,k,col))>max(array(ref,k,col))
        row['ids_vs_H10']=rows[new,k]['same']
        row['kl_vs_H10']=rows[new,k]['mean_kl']
        yield row
changes=[r for p in pairs for r in pairs_for(*p)]
with open(base/'effects.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=changes[0]);w.writeheader();w.writerows(changes)
for r in changes:
    print(*[r[j] for j in ('k','base','variant')], *[round(r['delta_'+i],3) for i in ('prefill_tps_percent','decode_tps_percent','window_ms','accepted_pct_pp')])
tasks={128:'Правка JSON',256:'Сцена Three.js',512:'Аудиогид'}
def chart(ref,new,title,stem):
    changes=list(pairs_for(ref,new))
    if len(changes)!=3:return
    img=Image.new('RGB',(1690,724),'#11171F')
    d=ImageDraw.Draw(img)
    def label(x,y,t,size=27,c='#F0F5F9',bold=False,center=False):
        font='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf'
        d.text((x,y),t,font=ImageFont.truetype(font,size),fill=c,anchor=('mm' if center else 'lm'))
    def line(y):d.line((42,y,1648,y),fill='#344252',width=2)
    mint='#65E8BB';light='#A6B6C5';warm='#FFAA87'
    label(45,50,title,38,bold=True)
    label(47,104,'Qwen4-35B-A3B    /    2 × RTX 2080 Ti 22 ГиБ    /    TP2 · NVLink    /    DFlash2 K7    /    1 изображение',24,light)
    centers=[367,674,954,1229,1496]
    for x,name in zip([121,*centers],['Вход','Префил, ток/с','Декод, ток/с','Окно, мс','Принятие','KLD к H10']):label(x,174,name,24,light,True,True)
    line(206)
    medians=[]
    for j,r in enumerate(changes):
        k=r['k'];y=251+j*124
        label(47,y,str(k)+'К',32,bold=True)
        label(47,y+44,tasks[k],21,light)
        for a,(col,n) in enumerate([('prefill_tps',0),('decode_tps',1),('window_ms',2),('accepted_pct',2)]):
            p,q=value(ref,k,col),value(new,k,col)
            txt=fmt(p,n)+' → '+fmt(q,n) if a<3 else fmt(q,n)+'%'
            label(centers[a],y,txt,26,bold=True,center=True)
            z=(q-p) if a>=2 else 100*(q/p-1)
            hue=light if abs(z)<.005 else (mint if (z>0)==(a!=2) else warm)
            label(centers[a],y+46,fmt(z,2,True)+['%','%',' мс',' п.п.'][a],24,hue,center=True)
        same=rows[new,k]['same_logits']=='True' and rows[new,k]['same']=='True'
        label(centers[4],y,'0' if same else '—',28,mint if same else warm,True,True)
        label(centers[4],y+46,('ID совпали' if rows[new,k]['same']=='True' else 'Разные ID'),22,light,center=True)
        medians.append((r['baseline_n'],r['candidate_n']))
        line(y+80)
    counts=' · '.join(str(a)+' → '+str(b) for a,b in medians) if len(set(medians))!=1 else str(medians[0][0])+' → '+str(medians[0][1])
    label(46,627,f'{ref} → {new}    ·    Число холодных запусков   {counts}    ·    В сериях показаны медианы',24,light)
    label(46,679,'Проверка логитов проведена отдельно со второй позиции каждого ответа. Скорость аудита в таблицу не входит.',22,light)
    img.save(base/(stem+'.png'))
chart('H10','H11K','Восемь изменений в одной сборке   /   H10 → H11K','H10-vs-H11K')
chart('STATIC','A2','Упаковка масштабов при отключённом LRU   /   STATIC → A2','STATIC-vs-A2')
chart('F0','F1','Дальние страницы для DFlash2   /   0 → 8 страниц','F0-vs-F1')
chart('F0','R4','Выбор кандидатов K7   /   исходный и дообученный','F0-vs-R4')
