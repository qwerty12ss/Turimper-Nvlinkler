"""CPU checks for queue and report paths. Never prepares a live model."""
from pathlib import Path
import tempfile,hashlib,ast,re,csv,json,os,subprocess,sys,shutil
import analyze
r=Path(__file__).resolve().parents[1]
n=Path(os.environ['N'])
b=Path(os.environ['B'])
assert n.name=='tp2-window20-nv-1216' and (n/'STOP').exists() and not (n/'state/key').exists()
for f in list((r/'lab').glob('*.py'))+[n/f for f in ('nv20.py','window18.py','conv19.py','active14.py','serve.py','mixwrap.py','wide.py','gdn_conv.py','h11qsa.py','hcfast.py','graph14.py')]:
 compile(f.read_text(),str(f),'exec')
for f in [r/'queue.sh',*(r/'lab').glob('*.sh')]:
 subprocess.run(['bash','-n',str(f)],check=True)
for f in ('gate.py','launch.py','lab.sh','graph14.py','d7.py','qsa10.py','rev2/k7_routes.py','session14.py','h12_pairmix.so','.build/site/vllm/models/qwen4_exp/nvidia/model.py'):
 assert (n/f).read_bytes()==(b/f).read_bytes(),f
assert 'NCCL_P2P_DISABLE' not in (n/'serve.py').read_text() and '18789' in (n/'serve.py').read_text()
assert (n/'trace14dir').read_text()==(r/'root').read_text()
with tempfile.TemporaryDirectory(dir=r.parent) as tmp:
 t=Path(tmp);(t/'data').mkdir();(t/'lab').mkdir();(t/'results').mkdir();(t/'private').mkdir()
 for name in ['report','profile','groups','push']:shutil.copyfile(r/f'lab/{name}.py',t/f'lab/{name}.py')
 p=Path((r/'root').read_text().strip())
 # Isolate all generated artifacts from both stored archives and future data.
 with tempfile.TemporaryDirectory(prefix='win20nv.',dir='/dev/shm') as tmpin:
    src=Path(tmpin)
    (t/'root').write_text(str(src))
    (t/'trace-path').write_text(str(src))
    old=r.parent/'H19-window'
    for f in (old/'private/events').iterdir():shutil.copyfile(f,src/f.name)
    analyze.R=t
    for k in ('128','256','512'):
        q='a'+k
        def read(name):return [json.loads(x) for x in (old/'results'/(name+q)/'results.jsonl').read_text().splitlines()]
        def put(name,rows):
            folder=t/'results'/(name+q);folder.mkdir();(folder/'results.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
        row=read('ab');audit=row[-4:];audit[1]['phase']='live1audit';audit[2]['phase']='jointaudit'
        put('base',read('base'));put('audit',audit)
        for key in ('trace','candidate','enhanced'):put(key,read('trace'))
        series=analyze.plan(k)
        assert len(series)==36 and all(set(series[i:i+3])==set(analyze.phase.values()) for i in range(0,36,3))
        put('speed',[dict(row[0],phase=mode) for mode in series])
        analyze.evaluate('a',k,'clean')
        shutil.copyfile(old/'data'/('kl-'+q+'.csv'),t/'data'/('kl-'+q+'.csv'))
    (t/'private/numeric.tar.gz').touch()
    subprocess.run([sys.executable,'-B',str(t/'lab/report.py'),'a'],check=True,cwd=t)
    assert 'Нужна повторная' not in (t/'RESULTS.md').read_text()
    assert len(list(csv.DictReader(open(t/'data/groups.csv'))))==5
print('PASS CPU only, mock inputs discarded')
