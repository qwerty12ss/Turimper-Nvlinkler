"""Re-apply H22c to clean H20 source files under a throwaway directory, never modify either server."""
import tempfile,sys,os,shutil,hashlib
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(Path(__file__).parent/'v3'))
from overlay import install
base,dst=(Path(os.environ[k])for k in ('H20_BASE','E'))
files=['d7.py','stage13.py','transport12.py','wide.py']
files+=['.build/site/vllm/'+path for path in ('model_executor/models/qwen3_dflash2.py','model_executor/models/qwen3_dflash.py','model_executor/layers/logits_processor.py','v1/worker/gpu/model_runner.py')]
with tempfile.TemporaryDirectory(dir='/dev/shm') as temp:
    root=Path(temp)
    (root/'STOP').touch()
    for p in files:
        (root/p).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(base/p,root/p)
    for it in range(2):
        install(root,Path('v3/lab/h22.so'))
        for p in files+[f.name for f in Path('v3/src').glob('*.py')]+['h22.so']:
            assert (root/p).read_bytes()==(dst/p).read_bytes(),p
            if not it:print(p,hashlib.sha256((root/p).read_bytes()).hexdigest())
