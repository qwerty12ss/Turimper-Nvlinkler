from pathlib import Path
import subprocess as sp,os,re,csv,collections
h=Path(__file__).parent.resolve()
os.environ['PATH']='/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:/usr/local/cuda-13.0/bin:'+os.environ['PATH']
records=[]
for n in [h/'merge.so',h/'combine.so',h/'words.so',h/'stripes.so']:
    src=sp.check_output(['cuobjdump','-sass',n],text=True)
    for code in src.split('Function : ')[1:]:
        sym=code.partition('\n')[0]
        if not re.search('stripes13|words13|words2|7merge13ILi0ELi0ELi0E|8grouped2ILi4ELi16ELi1ELi0E',sym):continue
        k=sp.check_output(['c++filt',sym],text=True).split('(')[0].replace('void ','').strip()
        ops=re.findall(r'(?m)^\s*/\*[a-f0-9]+\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)[ ;]',code)
        row=dict(file=n.name,kernel=k,total=len(ops))
        for op in ('HMMA','LDL','STL','SHFL','LDG','STG','HMUL2','IMAD','PRMT','LOP3','LEA','SHF.'):
            row[op]=sum(v.startswith(op) for v in ops)
        records.append(row)
assert len(records)==108 and not any(r['LDL']+r['STL'] for r in records)
with open(h/'word_sass.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
print(len(records),'kernels checked')
