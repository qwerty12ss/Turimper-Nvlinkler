"""One private manual run. Bounded admission, no preemption, restore STOP on exit."""
import time,os,json,csv,subprocess,re,sys,signal,fcntl,socket,contextlib
from stage_tp import B,U,Z,reports,prior
from pathlib import Path
assert __debug__
os.umask(0o077)
def log(*a):print(time.strftime('%F %T'),*a,flush=True)
rows=[];checks=[]
def write(file,data):
    fields=list(data[0])
    with open(file,'w') as f:
        out=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');out.writeheader()
        out.writerows(data)
env=dict(os.environ,E=str(Z),eng=str(Z),X=str(Z),Z=str(Z),T=str(U),L=str(reports/'H15-audit'),FAST_PLAN='1',GDN14='packed',
         Q14='01',HC14='2',DUO14='1',PYTHONFAULTHANDLER='1')
for key in ['CUDA_CACHE_PATH','CUDA_VISIBLE_DEVICES','TMPDIR','PYTHONPATH']:env.pop(key,None)
def obs(size,mode,name,phase='clean',count=1):
    tag=f'{name}{size}p{mode}'
    log('run',tag,phase)
    plan=','.join([f'18:{phase}:fox']*count)
    result=U/'results'/tag
    if not (result/'done').exists():
        cmd=['bash','lab.sh','-B',str(U/'collect.py'),tag,str(size),plan,'--new']
        subprocess.run(cmd,env=dict(env,PP_MODE=str(mode)),cwd=Z,timeout=275,check=True)
    records=list(map(json.loads,(result/'results.jsonl').read_text().splitlines()))
    ctrl=[json.loads(line) for line in (prior/f'results/cold{size}/results.jsonl').read_text().splitlines()]
    assert len(records)==count
    for i,r in enumerate(records):
        keys='tag k phase image_tokens local_count cached prefix_hits prefix_queries mm_hits mm_queries generated prefill_s ttft_s visible_s wall_s decode_tps accepted_pct window_ms windows accepted answer_ok stopped cache_safe preemptions mismatch'.split()
        row={key:r[key] for key in keys}
        row.update(pp_mode=mode,same_ids=r['id_hash']==ctrl[0]['id_hash'],same_text=r['text_hash']==ctrl[0]['text_hash'],routes=str(r['pp17']))
        rows.append(row);write('tp2_times.csv',rows)
        assert r['image_tokens']==1024 and r['local_count']==1024*size and r['cached']==ctrl[bool(i)]['cached']
        assert r['answer_ok'] and r['stopped'] and r['cache_safe'] and not r['mismatch'] and not r['preemptions']
        assert row['same_ids'] and row['same_text'],tag
        if phase=='audit' and mode==3 and i==0:
            log('audit',size,r['pp17'])
            assert len(r['pp17'])==2 and all(int(x[2])==30*(size*1024//4608) and int(x[3])>0 for x in r['pp17'])
    return records
def compare(ref,cur):
    import kl
    check=kl.compare(ref['tag'],cur['tag'])
    checks.append(check);write('tp2_kl.csv',checks)
    log('vocab',check)
    assert check['positions']==check['n']==check['m']==check['common']==check['same_bits']==ref['generated']
    assert not check['bad_argmax'] and not check['max']
def run():
    sys.path.insert(0,str(U))
    obs(128,3,'pilot',count=2)
    for k in (128,256,512):
        seq=[0,3] if k!=256 else [3,0]
        clean={mode:obs(k,mode,'clean',count=3) for mode in seq}
        log('prefill speed %',k,100*(clean[0][0]['prefill_s']/clean[3][0]['prefill_s']-1))
        audit={mode:obs(k,mode,'bits','audit',2) for mode in reversed(seq)}
        for i in [0,1]:compare(audit[0][i],audit[3][i])
    log('PASS TP2')
def interrupted(*args):raise KeyboardInterrupt
def main():
    assert Z.name=='tp2-H17-prefill-1216' and (Z/'STOP').is_file() and not (Z/'state/key').exists()
    assert U.is_relative_to(B) and (U/'collect.py').is_file()
    lock=(reports/'H13-lab/cardlock').open('r+')
    log('waiting for TP2 laboratory lock')
    signal.signal(signal.SIGALRM,interrupted)
    signal.alarm(1800)
    try:fcntl.flock(lock,fcntl.LOCK_EX)
    finally:signal.alarm(0)
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    # Use the same admission control as H17. Decline an occupied machine.
    ids=['GPU-PAIR-A0','GPU-PAIR-A1']
    for gpu in ids:
        use=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
        assert int(use)<1024,('busy',gpu)
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])//1048576>=90
    with socket.socket() as test:test.bind(('127.0.0.1',18767))
    log('acquired TP2 lock, starting private engine')
    signal.signal(signal.SIGTERM,interrupted)
    proc=None
    engine=Z/'engine.log'
    with engine.open('xb') as f:
        try:
            (Z/'STOP').unlink()
            proc=subprocess.Popen(['bash','lab.sh','-B','gate.py','serve.py'],stdout=f,stderr=subprocess.STDOUT,env=env,cwd=Z)
            for _ in range(240):
                assert proc.poll() is None,'early server stop'
                if 'Application startup complete.' in engine.read_text(errors='replace'):break
                time.sleep(2)
            else:raise TimeoutError('vLLM startup')
            run()
        finally:
            (Z/'STOP').touch()
            if proc:
                proc.wait(timeout=65)
                (Z/'state/key').unlink(missing_ok=True)
                (Z/'state/h14-signing-key').unlink(missing_ok=True)
            log('stopped private engine')
if __name__=='__main__':main()
