from pathlib import Path
import collections,subprocess,re,csv,os,hashlib
W=Path(__file__).parent
B=Path(os.environ['B'])
out=[]
for d,name in [(B,k) for k in ('libdelta','qsa12','hcnext','libstatic15','fuse18','head18','h12_pairmix')]+[(W/'hw',k) for k in ('gdn','qsa','w13','w2','dense','hc')]:
    p=d/(name+'.so');sha=hashlib.sha256(p.read_bytes()).hexdigest()
    data=subprocess.check_output(['cuobjdump','-sass',str(p)],text=True)
    for unit in re.split(r'Function :\s*',data)[1:]:
        fn=unit.splitlines()[0].strip()
        if not any(k in fn for k in ('verifyRows','finishDelta','score11','score19','up4','local18','lower19','upper19','multiply15','dense19','head18','merge13','grouped2','narrow13')):continue
        op=re.findall(r'/\*[0-9A-Fa-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9.]+)\s',unit)
        assert op,fn
        out.append(dict(src=name,symbol=fn,inst=len(op),**{i:sum(j.startswith(i) for j in op) for i in ('HMMA','FFMA','LDG','LDG.E.128','LDL','STL','STS','LDS','SHFL','BRA','WARPSYNC','BAR','MUFU','IMAD','IADD','LOP3')},sha=sha))
with (W/'data/sass.csv').open('w') as f:
    c=csv.DictWriter(f,fieldnames=out[0]);c.writeheader();c.writerows(out)
for r in out:
    if 'verifyRowsILi2' in r['symbol'] and 'Lb0' not in r['symbol']:
        print(r['src'],{k:r[k] for k in ('inst','LDG','WARPSYNC','FFMA','SHFL','LDL','STL')})
print(len(out),'kernels')
