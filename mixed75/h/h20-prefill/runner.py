"""Run dedicated two-rank lab under scheduler, isolated from other jobs."""
import time,os,json,subprocess,re,sys,signal,fcntl,socket,contextlib,shutil,secrets
from stage import Y,U,W,F,raw
from pathlib import Path
assert __debug__
os.umask(0o077)
reports=Path(os.environ['E']).parent/'reports'
prior=reports/'H17-draft'
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
env=dict(os.environ,E=str(W),eng=str(W),X=str(W),Z=str(W),T=str(U),L=str(reports/'H15-audit'),FAST_PLAN='1',GDN14='packed',
         Q14='01',HC14='2',DUO14='1',PYTHONFAULTHANDLER='1',PP_MODE='3')
for key in ['CUDA_CACHE_PATH','CUDA_VISIBLE_DEVICES','TMPDIR','PYTHONPATH']:env.pop(key,None)
sys.path.insert(0,str(U))
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def obs(tag,size,mode,phase='clean',count=1,watch=0,shadow=0,keep=0):
    log('run',tag,size,mode,phase,count,watch,shadow)
    for fname in ['watch20.py','extras.py']:
        if (F/'src'/fname).exists():shutil.copyfile(F/'src'/fname,W/fname)
    plan=','.join([f'18:{phase}:fox']*count)
    result=U/'results'/tag
    if not (result/'done').exists():
        cmd=['bash','lab.sh','-B',str(U/'collect.py'),tag,str(size),plan]+([] if keep else ['--new'])
        subprocess.run(cmd,env=dict(env,P20=str(mode),WATCH=str(watch),SHADOW=str(shadow)),cwd=W,timeout=650,check=True)
    records=read(result/'results.jsonl')
    ctrl=read(prior/f'results/cold{size}/results.jsonl')
    assert len(records)==count
    for i,r in enumerate(records):
        matches=r['id_hash']==ctrl[0]['id_hash'] and r['text_hash']==ctrl[0]['text_hash']
        log(tag,r['cached'],r['generated'],round(r['prefill_s'],4),r['chunks'],matches)
        assert r['prompt_ids_equal'] and r['image_tokens']==1024 and r['local_count']==1024*size and r['cached']==ctrl[bool(i or keep)]['cached']
        assert r['answer_ok'] and r['stopped'] and r['cache_safe'] and not r['mismatch'] and not r['preemptions'] and matches
    return records
def compare(ref,cur):
    import kl
    r=kl.compare(ref['tag'],cur['tag'])
    log('KLD',r)
    assert r['positions']==r['n']==r['m']==r['common']==r['same_bits']==ref['generated'] and not r['bad_argmax'] and not r['max']
def run(job):
    files=Y/'tasks';files.mkdir(exist_ok=True)
    def action(p):
        log('processing',p.name)
        exec(compile(p.read_text(),str(p),'exec'),globals())
        log('success',p.name)
    action(F/job)
    for _ in range(90):
        seq=sorted(files.glob('*.task'))
        if seq:
            p=seq[0];p=p.rename(p.with_suffix('.started'))
            if p.read_text().strip()=='end':return
            action(p)
            p.rename(p.with_suffix('.done'))
            return runqueue(files)
        time.sleep(2)
def runqueue(files):
    for _ in range(90):
        seq=sorted(files.glob('*.task'))
        if seq:
            p=seq[0];p=p.rename(p.with_suffix('.started'))
            if p.read_text().strip()=='end':return
            log('processing',p.name)
            exec(compile(p.read_text(),str(p),'exec'),globals())
            log('success',p.name)
            p.rename(p.with_suffix('.done'))
            return runqueue(files)
        time.sleep(2)
def interrupted(*args):raise KeyboardInterrupt
def main():
    assert W.name=='tp2-prefill20-1216' and (W/'STOP').is_file() and not (W/'state/key').exists()
    lock=(reports/'H13-lab/cardlock').open('r+')
    log('waiting for TP2 laboratory lock')
    signal.signal(signal.SIGALRM,interrupted);signal.alarm(10800)
    try:fcntl.flock(lock,fcntl.LOCK_EX)
    finally:signal.alarm(0)
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    # A previous holder may have closed its lock before CUDA teardown completed.
    log('TP2 lock held, waiting for memory release')
    for attempt in range(60):
        high=0
        for gpu in ['GPU-PAIR-A0','GPU-PAIR-A1']:
            use=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
            high=max(high,int(use))
        free=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1048576
        if high<1024 and free>=90:break
        time.sleep(2)
    else:raise RuntimeError(('device still in use',high,free))
    with socket.socket() as test:test.bind(('127.0.0.1',18781))
    log('acquired TP2 lock, starting private engine')
    signal.signal(signal.SIGTERM,interrupted)
    proc=None
    engine=W/'engine.log'
    if engine.exists():engine.rename(W/('engine-'+str(int(time.time()))+'.log'))
    (W/'state/h14-signing-key').write_bytes(secrets.token_bytes(32))
    with engine.open('xb') as f:
        try:
            (W/'STOP').unlink()
            proc=subprocess.Popen(['bash','lab.sh','-B','gate.py','serve.py'],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=W)
            for _ in range(240):
                assert proc.poll() is None,'early server stop'
                if 'Application startup complete.' in engine.read_text(errors='replace'):break
                time.sleep(2)
            else:raise TimeoutError('vLLM startup')
            try:run(sys.argv[1])
            except Exception:
                import traceback
                traceback.print_exc()
                if proc.poll() is None and not (W/'STOP').exists():
                    log('await recovery in queue')
                    runqueue(Y/'tasks')
        finally:
            (W/'STOP').touch()
            if proc:proc.wait(timeout=65)
            (W/'state/key').unlink(missing_ok=True)
            (W/'state/h14-signing-key').unlink(missing_ok=True)
            log('stopped private engine')
if __name__=='__main__':main()
