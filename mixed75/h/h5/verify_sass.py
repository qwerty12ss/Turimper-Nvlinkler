"""Compare the ordered SASS instructions, including control fields, across NVCC builds."""
import sys,subprocess,re,hashlib
from pathlib import Path
def signature(path):
 text=subprocess.check_output(['cuobjdump','-sass',str(path)],text=True)
 data=[]
 for func in text.split('Function : ')[1:]:
  name=func.splitlines()[0].strip()
  # Normalize the path-dependent CUDA anonymous namespace only.
  name=re.sub(r'_GLOBAL__N__\w+?qsa_h_cu_\d+_?[a-f0-9]+(?=39qsa_sparse)', '_LOCAL_', name)
  if 'qsa_sparse_paged_gqa_splitk_wmma_kernel' in name:
   name=name[name.index('qsa_sparse_paged_gqa_splitk_wmma_kernel'):]
  words=re.findall(r'/\* (0x[0-9a-f]{16}) \*/',func)
  assert len(words)>50,name
  data.append((name,len(words),hashlib.sha256(''.join(words).encode()).hexdigest()))
 assert data
 return sorted(data)
if __name__=='__main__':
 root=Path(sys.argv[1])
 for p in ('.build/site/vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so','route75.so'):
  for name,n,digest in signature(root/p):
   print(p,name,n,digest)
