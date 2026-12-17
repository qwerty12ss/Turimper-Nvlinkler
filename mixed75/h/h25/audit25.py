from pathlib import Path
import os,json,hashlib,ast,re,csv
F=Path.cwd();P=Path(os.environ['P']);Y=Path(os.environ['Y'])
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else '-'
def relevant(p):
 for a in p.rglob('*'):
  if a.suffix in ['.py','.so','.choice','.npy','.u8','.bin','.cu','.sh'] and 'state' not in a.parts and a.is_file():yield a.relative_to(p)
for base,new in [('H15-audit-1216','prefill20-1216'),('window-1216','window20-nv-1216'),('H15-audit-1216','H19-draft-1216')]:
 a=P/('tp2-'+base);b=P/('tp2-'+new)
 changes=[n for n in relevant(b) if h(a/n)!=h(b/n)]
 print(new,len(changes),'different in H25:',[str(n) for n in changes if h(b/n)!=h(Y/n)])
m=json.loads((F/'lab/source/mixed75/h/h25/manifest.json').read_text())
assert all(h(Y/n)==x['after'] for n,x in m.items())
print('verified',len(m))
log=(Y/'engine.log').read_text(errors='replace')
print('captures',log.count('Window18 V {'),'V',log.count('H14 key V'),'masks',len(re.findall('H19 active [01] 11 ',log)),'PP20 hits',log.count('PP20 hits'))
for row in csv.DictReader(open('data/vs-H19.csv')):
 assert row['H19_windows']==row['H25_windows']
 print(row['k'],row['task'],row['phase'],*[round(100*(float(row['H25_'+n])/float(row['H19_'+n])-1),2) for n in ['prefill_s','decode_tps','window_ms','ttft_s']])
