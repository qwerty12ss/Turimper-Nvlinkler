"""Generate primary Markdown table rows at presentation precision, from unrounded CSVs."""
from aggregate import A,load,avg
import re,sys
def num(x,digits=2,sign=False):
    return format(float(x),('+' if sign else '')+'.'+str(digits)+'f').replace('.',',').replace('-','−')
def group(n):
    return f'{int(n):,}'.replace(',',' ')
def row(*cells):
    return '| '+' | '.join(cells)+' |'
def pair(r,n=3,f=1):
    return ' → '.join(num(f*float(r[z]),n) for z in ('split','local'))
def pct(r):return num(r['pct'],2,True)+'%'
def ci(r):
    return pct(r)+' ['+num(r['lo'],2,True)+', '+num(r['hi'],2,True)+']'
def table(name):return load(A/'summary'/(name+'.csv'))
def get(name,**kwargs):
    [r]=[x for x in table(name) if x.get('session')=='A' and all(x[k]==v for k,v in kwargs.items())]
    return r
def generate():
    lines=[]
    n=0
    for k in ('256','512'):
        for t,desc in [('guide','аудиогид'),('print','типография'),('scene','Three.js')]:
            def read(v,m):return get('six',k=k,job=t,version=v,metric=m)
            w=read('H19','wall_s')
            n+=int(w['generated'])
            lines.append(row(k+'К · '+desc,group(w['generated']),pair(w),pct(w),pair(read('H19','decode_tps'),2),pair(read('H15','wall_s'))))
    def agg(v,m):return get('aggregate',k='all',version=v,metric=m)
    w=agg('H19','wall_s')
    lines.append(row(*['**'+u+'**' for u in ['Итого',group(n),pair(w),pct(w),pair(agg('H19','decode_tps'),2),pair(agg('H15','wall_s'))]]))
    ks=['64','128','256','512']
    for k in ks:
        def short(m):return get('short',k=k,version='H19',metric=m)
        win,wall=short('window_ms'),short('wall_s')
        lines.append(row(k+'К',pair(win),ci(win),pair(short('decode_tps'),2),pair(wall,0,1000),ci(wall)))
    for k in ks:
        cold=' → '.join(num(get('cold',k=k,graph=g)['prefill_s']) for g in 'SB')
        rec=get('checks',k=k,job='fox')
        ratio='/'.join(str(int(float(rec[m]))) for m in ['accepted','proposed'])
        lines.append(row(k+'К',cold,group(short('wall_s')['cached']),pair(short('ttft_s'),0,1000),pair(short('visible_s'),0,1000),ratio))
    for k in ks:
        def prof(m):return get('profile_us',k=k,version='H19',metric=m)
        cost=sum(float(prof(m)['split']) for m in ('barrier','join'))
        span=prof('span')
        lines.append(row(k+'К',num(cost,1),num(prof('score')['delta'],1),num(prof('select')['delta'],1),pair(span,1),num(span['delta'],1,True)))
    for k in ['256','512']:
        for system,label in [('aux','запасная, NCCL SHM'),('main','основная, NV2')]:
            batch=[r for r in table('transport_us') if r['k']==k and r['system']==system]
            lines.append(row(k+'К',label,*[num(avg(batch,m),1) for m in ['score','selection','postselect','whole']]))
    return lines
def main():
    path=A/'PRIMARY.md'
    text=path.read_text().splitlines()
    ix=[i for i,line in enumerate(text) if re.match(r'^\| (?:[0-9]+К|\*\*Итого)',line)]
    rows=generate()
    assert len(rows)==len(ix)==23
    changes=sum(text[i]!=line for i,line in zip(ix,rows))
    if '--update' in sys.argv:
        for i,line in zip(ix,rows):
            if line!=text[i]:print(i+1,line)
            text[i]=line
        path.write_text('\n'.join(text)+'\n')
    else:assert changes==0,changes
    print('Primary tables:',len(rows),'rows,',changes,'changed')
if __name__=='__main__':main()
