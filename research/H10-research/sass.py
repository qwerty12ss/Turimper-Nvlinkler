"""Static SM75 inventory. cuobjdump and nvdisasm only, no loading of kernels or CUDA context."""
import os,subprocess,re,csv,hashlib
from collections import Counter,defaultdict
from pathlib import Path
src=Path(os.environ['PROD9'])
h9=Path(os.environ['H9'])
tools='/opt/vllm-2080ti/venv/lib/python3.12/site-packages/nvidia/cu13/bin:/usr/local/cuda-13.0/bin'
os.environ['PATH']=tools+':'+os.environ['PATH']
stages=defaultdict(set)
for row in csv.DictReader(open(h9/'results/profile/kernel_stages512.csv')):
    stages[row['name']].add(row['phase']+'-'+row['block'])
def run(*a):return subprocess.check_output(a,text=True)
rows=[]
files=sorted(src.glob('*.so')) + sorted((src/'.build/site/vllm/models/qwen4_exp/nvidia/ops').glob('*.so'))
for f in files:
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    res=run('cuobjdump','-res-usage',str(f))
    sass=run('cuobjdump','-sass',str(f))
    resources={}
    for unit in re.split(r'arch = ',res)[1:]:
        if not unit.startswith("sm_75\n"):continue
        for name,regs,stack,shared,local in re.findall(r'Function ([^:\n]+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',unit):
            resources[name]=list(map(int,(regs,stack,shared,local)))
    names=subprocess.check_output(['c++filt','-p'],text=True,input='\n'.join(resources)+'\n').splitlines()
    demangled=dict(zip(resources,names))
    for a in re.split('arch = ',sass)[1:]:
        if not a.startswith('sm_75\n'):continue
        for block in re.split(r'Function : ',a)[1:]:
            name=block.splitlines()[0].strip()
            if name not in resources:continue
            cnt=Counter(re.findall(r'/\*[0-9a-fA-F]+\*/\s+(?:@!?[UP]+\d+\s+)?([A-Z][A-Z0-9_]*)',block))
            regs,stack,shared,local=resources[name]
            symbol=demangled[name]
            item=dict(module=f.name,name=symbol,trace512=' '.join(sorted(stages[symbol])),regs=regs,stack=stack,smem_static=shared,local=local,static_instructions=sum(cnt.values()))
            item.update({op:cnt[op] for op in ('HMMA','IMMA','LDL','STL','LDG','STG','LDS','STS','LDSM','SHFL','BAR','DEPBAR','FFMA','HFMA2','MUFU')})
            rows.append(dict(**item,sha256=sha))
    print(f.name,len(resources),flush=True)
assert rows and all(i['static_instructions'] for i in rows)
with open('sass.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
