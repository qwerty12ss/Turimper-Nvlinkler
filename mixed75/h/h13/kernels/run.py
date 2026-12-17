"""Start sequential, isolated microbenchmarks using the H13 lab GPU gate."""
from pathlib import Path
import sys,os,datetime,argparse,subprocess
from generate import HERE,BASE,verify,sha
from summarize import save
def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('--rounds',type=int,default=21)
    ap.add_argument('--only',choices=['both','qsa','w13'],default='both')
    args=ap.parse_args()
    assert __debug__ and 1<=args.rounds<=501
    assert Path.cwd().resolve()==(BASE.parent/'tp2-H13-lab-engine-1216').resolve()
    assert not Path('STOP').exists() and os.environ.get('VLLM_API_KEY'), 'use H13 lab.sh gate.py'
    verify()
    subprocess.run(['sha256sum','-c','manifest.sha256'],cwd=HERE,check=True)
    physical=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
    assert len(physical)==2 and os.environ['CUDA_VISIBLE_DEVICES'].split(',')==physical
    path=HERE/datetime.datetime.now().strftime('results-%Y%m%d-%H%M%S-%f')
    path.mkdir()
    print('H13 MICRO OUTPUT',path,flush=True)
    (path/'manifest.sha256').write_bytes((HERE/'manifest.sha256').read_bytes())
    env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':'3,4',
         'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1',
         'TRITON_CACHE_DIR':str(path/'triton'),'CUDA_CACHE_PATH':str(path/'driver'),
         'TMPDIR':str(path)}
    env.pop('VLLM_API_KEY',None)
    for op in (['qsa','w13'] if args.only=='both' else [args.only]):
        subprocess.run([sys.executable,'-Bu',str(HERE/f'bench_{op}.py'),str(path),str(args.rounds)],
                       cwd=HERE,env=env,check=True)
        save(path,op)
    (path/'COMPLETE').write_text(args.only+'\n')
    print('Completed',path,flush=True)
if __name__=='__main__':main()
