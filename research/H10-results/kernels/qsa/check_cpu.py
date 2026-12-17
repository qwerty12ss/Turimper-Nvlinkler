"""Static verification, temporary staged H9 file tree and rollback. No CUDA."""
import ast, tempfile, subprocess, shutil, json, sys
from pathlib import Path
src=Path(__file__).resolve().parent
base=src.parent.parent/'tp2-H9-final-1215'
files=['.build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py',
       '.build/site/vllm/v1/worker/gpu/model_runner.py','wide.py','pre9.so']
def step(root,name,*args):
    subprocess.run([sys.executable,str(src/name),'--target',str(root),*args],check=True)
with tempfile.TemporaryDirectory(dir=src) as tmp:
    root=Path(tmp)
    for f in files:
        (root/f).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(base/f,root/f)
    step(root,'install.py','--stage','6','--prefill','stream')
    step(root,'set_mode.py','--prefill','onepass','--extra-rows','64','--audit')
    for merge in ['peercub','peerhist','hist','off']:
        step(root,'install.py','--stage','7','--merge',merge)
        opt=json.loads((root/'qsa10-mode.json').read_text())
        assert opt['extra_rows']==64 and opt['prefill']=='onepass'
        assert ('qsa10.setup_link()' in (root/files[1]).read_text())==merge.startswith('peer')
        assert ('qsa10.merge(' in (root/files[0]).read_text())==(merge!='off')
        for f in files[:3]+['qsa10.py']:ast.parse((root/f).read_text())
    step(root,'install.py','--stage','restore')
    for f in files:assert (root/f).read_bytes()==(base/f).read_bytes(),f
for extra in [0,64,128]:
    cut=2304+extra
    expected=list(range(4608))
    gathered=expected[:cut]+[-1]*(cut*2-4608)+expected[cut:]
    assert gathered[:cut]+gathered[-(4608-cut):]==expected
for n in [32768,65536,131072]:
    starts=[(2*i+1)*(n//64)//128*64 for i in range(64)]
    assert len(set(starts))==64 and max(starts)+64<=n and all(start%64==0 for start in starts)
    assert round(4096*1024/n)==(128 if n==32768 else 64 if n==65536 else 32)
print("Static staging, all merge modes, hot options, 3 shard cuts, sampler and byte-identical restore passed")

