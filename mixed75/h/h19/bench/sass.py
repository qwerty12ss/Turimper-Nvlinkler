import os,re,csv,subprocess as sp
os.environ['PATH']='/usr/local/cuda-13.0/bin:/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:'+os.environ['PATH']
from pathlib import Path
T=Path(os.environ['F'])
Z=Path(os.environ['Z'])
records=[]
for name,src in [('prior',Path(os.environ['X18'])/'src/candidate.so'),('H19',T/'src/candidate.so'),('shortlist',T/'fused/shortlist.so'),('target_head',Path(os.environ['Y'])/'head18.so'),('hc',Path(os.environ['Y'])/'fuse18.so')]:
    text=sp.check_output(['/usr/local/cuda-13.0/bin/cuobjdump','--dump-sass',str(src)],text=True)
    for code in text.split('Function : ')[1:]:
        symbol=code.splitlines()[0].strip()
        if name in ('H19','prior') and not any(k in symbol for k in ('build','verify','distribute17','exchange17','fence17','grouped2')):continue
        ops=re.findall(r'/\*[0-9a-f]{4,8}\*/\s+(?:@!?P\d\s+)?([A-Z0-9_]+)',code)
        assert ops
        records.append(dict(name=name,symbol=symbol,count=len(ops),**{k:ops.count(k) for k in ('LDG','STG','LDL','STL','HMMA','FFMA','SHFL','BRA','BAR','MEMBAR')}))
with (T/'data/sass.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n');w.writeheader();w.writerows(records)
