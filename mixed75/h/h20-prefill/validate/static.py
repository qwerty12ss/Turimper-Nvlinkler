"""Reproduce the overlay in a temporary directory, compare patched files to lab."""
from pathlib import Path
import tempfile,sys,os,shutil
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import stage
names=['active14.py','mixed.py','repeat75.py','.build/site/vllm/model_executor/layers/fused_moe/experts/fused_humming_moe.py','.build/site/vllm/model_executor/layers/fused_moe/runner/moe_runner.py']
for p in root.rglob('*.py'):
    compile(p.read_text(),str(p),'exec')
with tempfile.TemporaryDirectory(dir=os.environ['Y']) as tmp:
    lab=stage.W
    stage.W=Path(tmp)
    for name in names:
        (stage.W/name).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(stage.base/name,stage.W/name)
    stage.patch_sources()
    for name in names:
        assert (stage.W/name).read_bytes()==(lab/name).read_bytes(),name
    for name in ['pp20','hc20','blas20','act20','watch20','extras','warm20','short20','policy20','n20','hcn20']:
        assert (root/'src'/(name+'.py')).read_bytes()==(lab/(name+'.py')).read_bytes(),name
    print('syntax, H17 overlay and service patch replay pass')
