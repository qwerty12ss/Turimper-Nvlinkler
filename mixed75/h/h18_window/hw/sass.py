from data18 import *
import subprocess as sp,re
from collections import Counter
os.environ['PATH']='/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:'+os.environ['PATH']
rows=[]
for file in [T/'hw/mat.so',T/'hw/fuse.so',T/'hw/head.so',Z/'libstatic15.so',Z/'hcnext.so']:
    dump=sp.check_output(['/usr/local/cuda-13.0/bin/cuobjdump','-sass',str(file)],text=True)
    for s in dump.split('Function : ')[1:]:
        name=s.splitlines()[0]
        if not any(a in name for a in ('mat18','local18','join18','head18','multiply15','downILi3ELb1ELi8ELi1ELi1EE')):continue
        inst=re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s+',s)
        assert inst
        rows.append(dict(file=file.name,kernel=name,instructions=len(inst),**{op:sum(x.startswith(op) for x in inst) for op in ('LDG','HMMA','LOP3','SHF','HFMA2','HMUL2','LDL','STL','ATOM','BAR','BRA','SHFL','F2F','STS','LDS')}))
save('sass.csv',rows)
