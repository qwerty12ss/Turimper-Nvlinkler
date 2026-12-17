from pathlib import Path
import os,json,csv,subprocess,re,statistics as st
from markdown_it import MarkdownIt
D=Path(os.environ['d'])
H=Path(os.environ['h10'])
R=Path(os.environ['r10'])
root=Path(__file__).resolve().parent
os.chdir(root)
def csvs(f):
 with open(f) as fp:return list(csv.DictReader(fp))
def compact(x):
 try:
    return int(x) if str(int(float(x)))==str(x) else round(float(x),6)
 except (TypeError,ValueError,OverflowError):return x
def mini(rows):
 return [{k:compact(v) for k,v in x.items()} for x in rows]
def gather(f):return mini([i for k in (128,256,512) for i in csvs(D/f'{f}{k}.csv')])
ki=gather('kernel_stages')
kernels=[[i[f] for f in 'k gpu phase region ms_per_step calls avg_us marker name grid block stream'.split()] for i in ki]
pp=gather('steps')
steps=[[r[k] for k in 'k gpu phase idx n_tokens ms idle_ms overlap_ms mark_ms kernels hw_coverage_pct'.split()] for r in pp]
mm=MarkdownIt('commonmark',{'html':False}).enable('table')
sections=['README','memory','draft','attention','compute','engines']
def portable(m):
 path=m[1]
 text=m[2]
 if path=='index.html':return '<a href="#prof">'+text+'</a>'
 if path.startswith('../../qwen4-fp8-sm75-tp2/'):
    return '<a href="https://github.com/qwerty12ss/Turimper-Nvlinkler/blob/e4c24984661239f584b899bd29647e399bbc525f/'+path.split('/',3)[-1]+'">'+text+'</a>'
 if path.startswith('../'):
    return text+' <small>(локальный архив)</small>'
 if path.startswith(('https://','http://','#')):return m[0]
 if Path(path).is_file() and Path(path).suffix in ('.csv','.py','.cu','.log','.cjs'):
    import base64
    payload=base64.b64encode(Path(path).read_bytes()).decode()
    return '<a download="'+Path(path).name+'" href="data:application/octet-stream;base64,'+payload+'">'+text+'</a>'
 return m[0]
def article(x):
 if not Path(x+'.md').exists():return ''
 s=mm.render(Path(x+'.md').read_text())
 for f in sections:s=s.replace('href="'+f+'.md"','href="#'+f+'"')
 s=re.sub(r'<a href="([^"]+)">(.*?)</a>',portable,s)
 return '<section class="article" id="'+x+'">'+s.replace('<table>', '<div class="scroll"><table>').replace('</table>', '</table></div>')+'</section>'
def load(f):return mini(csvs(f)) if Path(f).is_file() else []
data={'h':gather('hw'),'w':gather('within'),'n':mini(csvs(D/'ncu.csv')),'s':mini(csvs(H/'stages.csv')),'m':load('static-comparison.csv'),'a':load('static-audit.csv'),'t':load('static-telemetry.csv'),'k':kernels,'p':steps,'o':mini([i for i in csvs(R/'overall.csv') if i['tag']=='H10' and i['group'] in ('128','256','512')])}
js=Path('app.js').read_text()
subprocess.run(['node','--check','app.js'],check=True)
blob=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
parts=Path('layout.html').read_text().replace('%JS%',js).replace('%DATA%',blob)
parts=parts.replace('%ARTICLES%','\n'.join(article(x) for x in sections))
Path('index.html').write_text(parts)
print('Rows',len(ki),'steps',len(pp),'bytes',Path('index.html').stat().st_size)
