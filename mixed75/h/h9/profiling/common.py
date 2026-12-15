from pathlib import Path
import numpy as np,subprocess,csv,os,sys,json,re,time
from collections import Counter,defaultdict
L=Path(os.environ['lab']); F=Path(os.environ['f']); T=Path(os.environ['tmp'])
sys.path.insert(0,str(T/'py'))
def save(fn,data):
 if not data:return
 with Path(fn).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(t for x in data for t in x)));w.writeheader();w.writerows(data)
def read(fn):return list(csv.DictReader(open(fn)))
def get(k,r):
 file,=(L/'traces').glob(f'full{k}-tp{r}-*.tsv')
 lines=file.read_text().splitlines();info=lines[0]
 off=int(re.search('cupti_start_ns=(\\d+)',info)[1])
 rows={int(x['id']):x for x in csv.DictReader(lines[1:],delimiter='\t')}
 raw='\n'.join(x['kernel'] for x in rows.values())
 names=dict(zip(rows,subprocess.run(['c++filt','-p'],input=raw,text=True,capture_output=True,check=True).stdout.splitlines(),strict=True))
 ev=np.loadtxt(file.with_suffix('.events'),dtype='i8')
 ev=ev[np.argsort(ev[:,1],kind='stable')]
 ids,a,b=ev.T
 table=np.full(max(rows)+1,-1,dtype='i4')
 for i,x in names.items():
  if x.startswith('tag_'):table[i]=taglist.index(x[4:])
 tags=table[ids]; ticks=np.flatnonzero(tags==15)
 h=np.load(L/f'traces/full{k}-tp{r}-host.npy')
 m=np.load(L/f'traces/full{k}-tp{r}.npy').astype('i8')
 return file,info,off,rows,names,ids,a,b,tags,ticks,h,m
taglist='hc1 ple hc2 gdn qsa hc3 moe tail verify draft commit AR_end0 AR_exit cacheStart cacheEnd tick launch ready candidate'.split()
labels='HC PLE HC GDN QSA HC MoE tail verify DFlash commit TP exit cache exit setup launch ready candidates'.split()
def stage_map(t):
 stack=[];cat='setup';out=np.empty(len(t),dtype=np.int16)
 for i,tag in enumerate(t.tolist()):
  if tag in (11,13):stack.append(cat);cat=labels[tag]
  elif tag in (12,14):cat=stack.pop()
  else:cat=labels[tag]
  out[i]=labels.index(cat)
 assert not stack
 return out
