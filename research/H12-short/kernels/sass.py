"""Static SM75 instruction tally. No CUDA execution or runtime import."""
from pathlib import Path
import subprocess as sp,os,re,csv,collections
h=Path(__file__).parent.resolve()
r=h.parents[2]/'reports/qwen4-35b-sm75-tp2-20261204/performance/tp2-H11-H11K-engine-1216'
os.environ['PATH']='/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:/usr/local/cuda-13.0/bin:'+os.environ['PATH']
records=[]
for n in [r/'libmixed2.so',h/'sum.so',h/'mem.so',h/'out.so']:
    src=sp.check_output(['cuobjdump','-sass',n],text=True)
    for code in src.split('Function : ')[1:]:
        sym=code.partition('\n')[0]
        if not re.search('mix13|mix2|sum8|sum12|restore12|joinmask12',sym):continue
        k=sp.check_output(['c++filt',sym],text=True).split('(')[0].replace('void ','').strip()
        ops=re.findall(r'(?m)^\s*/\*[a-f0-9]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)[ ;]',code)
        act=collections.Counter(op for op in ops if op.startswith(('LDG','STG')))
        row=dict(file=n.name,kernel=k,total=len(ops),mma=sum(op.startswith('HMMA') for op in ops),
                 local=sum(op.startswith(('LDL','STL')) for op in ops),shuffle=sum(op.startswith('SHFL') for op in ops),
                 ldg=sum(op.startswith('LDG') for op in ops),stg=sum(op.startswith('STG') for op in ops),
                 memory=' '.join(f'{name}:{v}' for name,v in sorted(act.items())))
        records.append(row)
assert records and not any(r['local'] for r in records)
with open(h/'sass.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
print(len(records),'kernels checked')
