"""Verify independent H11 patches, compile the Triton variant and check undo without touching the source."""
from pathlib import Path
import tempfile,hashlib,subprocess,sys,os,shutil
os.environ.update(CUDA_VISIBLE_DEVICES='',TMPDIR='/dev/shm',PYTHONDONTWRITEBYTECODE='1')
src=Path(sys.argv[1]).resolve();d=Path(__file__).parent.resolve()
os.chdir(d)
refs=['wide.py','d7.py']+['.build/site/vllm/'+t for t in ['v1/worker/gpu/model_runner.py','v1/attention/backends/triton_attn.py','v1/attention/ops/triton_unified_attention.py','models/qwen4_exp/nvidia/ops/qsa_indexer.py','model_executor/models/qwen3_dflash.py','v1/worker/gpu/spec_decode/dflash2/speculator.py','model_executor/models/dflash2_sm75.py']]
def run(*a,exe=sys.executable):
    subprocess.run([exe,'-B',*a],check=True)
with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='h11-test.') as temp:
    tmp=Path(temp)/'tp2-H11-check'
    for ref in refs:
        f=tmp/ref
        f.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src/ref,f)
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='h11-test.') as trace:
        run('capture.py',tmp,'--dest',trace,'--tag','TRACE')
    run('patchfar.py',tmp)
    run('patchrank.py',tmp)
    run('patchscale.py',tmp,'256','--audit')
    run('patchhead.py',tmp,'2','64')
    for f in tmp.rglob('*.py'):
        compile(f.read_text(),str(f),'exec')
    run('check_triton_cpu.py',src,tmp,exe='/opt/vllm-2080ti/venv/bin/python')
    for f in ['patchhead','patchscale','patchrank','patchfar','capture']:
        run(f+'.py',tmp,'--undo')
    for ref in refs:
        assert (tmp/ref).read_bytes()==(src/ref).read_bytes(),ref
    print('H11 static, trace, far, rank8, scale, head and rollback passed')

