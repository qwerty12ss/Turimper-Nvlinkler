"""Plot measured paired statistics, never extrapolate from CUDA microbenchmarks."""
import csv,json,math,sys
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
src=Path(__file__).parent.resolve()
rows=list(csv.DictReader((src/'matched-stats.csv').open()))
table={(r['group'],r['model']):r for r in rows}
def fmt(z,p=1,plus=False):
    return (('+' if plus and z>0 else '')+f'{z:,.{p}f}').replace(',',' ').replace('.',',').replace('-','−')
pairs=(
    ('first40','40  /  Разные задачи, включая правки',['H10','R5-base','R5','R6-base','R6']),
    ('mixed','12  /  Языки и код',['H10','R6-base','R6']),
    ('D','8  /  Проверка кандидатов для выбора',['H10','R6-base','R6']),
    ('H','8  /  Отложенная проверка после выбора',['H10','R6-base','R6']),
    ('all68','68  /  Весь набор, включая подбор',['H10','R6-base','R6-p38','R6']),
)
parts=[(key,title,[m for m in names if (key,m) in table]) for key,title,names in pairs if (key,'H10') in table and len([m for m in names if (key,m) in table])>1]
assert parts
ymax=236+sum(89+len(names)*59 for _,_,names in parts)+173
W=1550
im=Image.new('RGB',(W,ymax),'#101721')
d=ImageDraw.Draw(im)
white='#f3f5f7';ink='#c6d1de';muted='#a3b4c6';teal='#65e5c4';gold='#ffbc82'
def t(x,y,s,size=25,col=white,b=False,align='l'):
    fn='/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf'
    f=ImageFont.truetype(fn,size)
    assert d.textlength(s,font=f)<=W-90,s
    d.text((x,y),s,font=f,anchor=align+'m',fill=col)
t(56,44,'QWEN4-35B-A3B     /     SM75     /     2 × RTX 2080 Ti 22 ГиБ     /     TP2     /     DFlash2 K7',23,teal,True)
t(55,105,'Декод на коротких запросах с изображением',45,white,True)
t(56,161,'Вход около 128К, из кэша 129 024 токена   •   high, greedy   •   16 декабря 2026',25,ink)
x=[62,610,802,1010,1270,1476]
for j,name in enumerate(['Сборка и дерево','Окно, мс','Окон','Принято','Декод, ток/с','К H10']):
    t(x[j],221,name,23,muted,True,'r' if j else 'l')
y=242
for group,title,models in parts:
    d.line((53,y,1497,y),fill='#384b60',width=2)
    t(61,y+37,title,26,'#a8c8ff',True)
    y+=72
    for model in models:
        r=table[group,model]
        def num(key):return float(r[key])
        row_winner=model==models[-1]
        if row_winner:d.rounded_rectangle((47,y,1501,y+56),9,fill='#153631')
        val=num('tps')
        delta=100*(val/float(table[group,'H10']['tps'])-1)
        v=r['variant']
        name={'H10':'H10','R5-base':'R5 · исходное дерево','R5':'R5 · '+v,'R6-base':'R6 · исходное дерево','R6-p38':'R6 · p38','R6':'R6 · '+v}.get(model,model)
        cells=[name,fmt(num('window'),3),fmt(num('windows'),0),fmt(num('accept'),2)+'%',fmt(val),'—' if model=='H10' else fmt(delta,1,True)+'%']
        for j,s in enumerate(cells):
            fg=(teal if row_winner else white) if j==4 or j==0 else (gold if j==5 and delta<0 else ink)
            t(x[j],y+29,s,26,fg,j==4 or row_winner,'r' if j else 'l')
        y+=59
    y+=17
d.line((53,y,1497,y),fill='#384b60',width=2)
t(59,y+37,'Для повтора одной задачи время и счётчики усреднены. В декод не входит первый токен.',24,ink)
t(59,y+79,'Принятие — доля подтверждённых предложений драфтера. Окно — время декода / число окон.',24,ink)
t(59,y+121,'Группы пересекаются. Все сравнения в таблице прошли сверку полных ID и текста с H10.',24,muted)
im.save(src/'H10-vs-H12.png')
print(im.size)
