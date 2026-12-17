import os,subprocess,sys,ast,tempfile,shutil,json
from pathlib import Path
import analyze
f=Path(__file__).resolve().parents[1]
a=Path(os.environ['A'])
r=Path(os.environ['R'])
assert (a/'STOP').exists() and a.name=='tp2-window21-aux-1217' and not (a/'state/key').exists() and not (a/'engine.log').is_symlink()
for p in [f/'queue.sh',f/'aux.sh',*(f/'lab').glob('*.sh')]:
 subprocess.run(['bash','-n',str(p)],check=True)
for p in [*(f/'lab').glob('*.py'),a/'nv20.py',a/'serve.py',a/'gate.py',a/'.build/site/vllm/h12route.py']:
 compile(p.read_text(),str(p),'exec')
assert '18817' in (a/'serve.py').read_text() and '18817' in (f/'lab/collect.py').read_text()
assert (a/'trace14dir').read_text()==(f/'root').read_text()
assert (a/'.build/site/vllm/keep21.so').read_bytes()==(f/'src/route.so').read_bytes()
assert "GPUS=os.environ['AUX_DEVICES'].split(',')" in (a/'gate.py').read_text()
assert "NCCL_P2P_DISABLE='1'" in (a/'serve.py').read_text()
assert (a/'lab.sh').read_bytes()==(Path(os.environ['X'])/'lab.sh').read_bytes()
with tempfile.TemporaryDirectory(dir=f.parent) as tmp:
 t=Path(tmp);(t/'data').mkdir();(t/'lab').mkdir();(t/'results').mkdir();analyze.R=t
 for k in ('128','256','512'):
    order=analyze.plan(k)
    assert len(order)==18 and len(set(tuple(order[i:i+3]) for i in range(0,18,3)))==6
    for name in ['speed','audit','base']:
        rows=[json.loads(i) for i in (r/'results'/(name+'b'+k)/'results.jsonl').read_text().splitlines()]
        if name=='speed':rows=[next(row for row in rows if row['phase']==s) for s in order]
        out=t/'results'/(name+'c'+k);out.mkdir()
        (out/'results.jsonl').write_text(''.join(json.dumps(i)+'\n' for i in rows))
    shutil.copyfile(r/'data'/('kl-b'+k+'.csv'),t/'data'/('kl-c'+k+'.csv'))
    analyze.evaluate('c',k,'clean')
 shutil.copyfile(f/'lab/model_report.py',t/'lab/model_report.py')
 subprocess.run([sys.executable,'-B',str(t/'lab/model_report.py')],check=True)
 assert (t/'MODEL.md').exists()
print('CPU only, archived inputs discarded')
