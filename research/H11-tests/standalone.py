from pathlib import Path
import os,sys,subprocess,time
root=Path(__file__).parent
logs=Path(os.environ['lab'])
assert Path.cwd().name.startswith('tp2-H11-tests-')
gate_ids=os.environ['CUDA_VISIBLE_DEVICES'].split(',')
ids=subprocess.check_output(['nvidia-smi','-i','3,4','--query-gpu=uuid','--format=csv,noheader'],text=True).split()
assert ids==gate_ids
for n in sys.argv[1:]:
    if n=='2':
        cmd=[sys.executable,'-Bu',str(root/'micro2.py')]
    elif n=='3':cmd=[sys.executable,'-Bu',str(root/'draft/benchfar.py')]
    elif n=='11L':cmd=[sys.executable,'-Bu',str(root/'qsa/11-local.py')]
    elif n=='5':cmd=[sys.executable,'-Bu',str(root/'draft/benchscale.py')]
    elif n in ('6','7','10','12'):
        cmd=['bash',str(root/'compute/run.sh'),n]
    elif n in ('8','9','11','8911','89'):
        cmd=[sys.executable,'-Bu',str(root/'qsa/bench.py'),'--test',*({'8911':['8','9','11'],'89':['8','9']}.get(n,[n])),'--rounds','19']
    else:raise ValueError(n)
    out=logs/f'micro-{n}.log'
    with out.open('w') as f:
        print(time.strftime('%F %T'),'Starting',n,flush=True)
        a=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':'3,4','TMPDIR':str(Path(os.environ['vault'])),'PYTHONDONTWRITEBYTECODE':'1'})
    print(time.strftime('%F %T'),n,'exit',a.returncode,out.read_text()[-232:],flush=True)
    if a.returncode: print('failed',n,flush=True)
