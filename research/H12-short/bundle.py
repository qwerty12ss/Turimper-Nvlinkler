from pathlib import Path
import re,zipfile,io,json,hashlib
src=Path(__file__).parent.resolve()
files={}
def add(p):
    p=src/p
    assert p.is_file() and p.resolve()==p
    files[p.relative_to(src).as_posix()]=p.read_bytes()
for f in """H10-vs-H12.png verify_archive.py matched-stats.csv matched.csv matched-cases.csv id-audit.csv draft-events.csv r6-lex-finalists.csv lexical.csv r6-final.json selected-build.json build.sha256 r6-active.csv bus_summary.csv timing-cases.csv heldout-repeats.csv diagnostics.csv reversals.csv headroom.csv headroom-cases.csv latency-bins.csv kernels/slot5.csv r5-finalists.csv r6-tune.csv""".split():
    add(f)
for s in ('h10-short','r6-validation','r6-holdout','r6-scripts','r6-confirm'):
    add(f'runs/{s}/summary.csv')
for p in (src/'runs').glob('*/done'):
    if p.parent.name=='far-small':continue
    add(p.parent.relative_to(src)/'runs.jsonl')
def clean(s):
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',lambda m:m.group(0) if m[2] in files else m[1],s)
files['README.md']=(clean((src/'README.md').read_text())+'\n\nАрхив содержит измерения и хеши. Ссылки на код локального стенда исключены. Отрицательный номер повтора в журналах обозначает прогрев.\\n'.replace('\\n','\n')).encode()
for n,z in files.items():
    if n.endswith('png'):continue
    t=z.decode()
    assert not any(key in t for key in ('/home/','/dev/shm','Bearer ','Authorization:','/mnt/','state/key','@gmail.')),n
    if n.endswith('jsonl'):
        for r in t.splitlines():
            obj=json.loads(r)
            assert not ({'text','content','output_ids','messages','completion','reasoning_content','input_ids'}&obj.keys())
            assert isinstance(obj['prompt'],int) and (obj.get('reasoning') is None or isinstance(obj['reasoning'],int))
files['SHA256SUMS']=(''.join(hashlib.sha256(z).hexdigest()+'  '+n+'\n' for n,z in sorted(files.items()))).encode()
with zipfile.ZipFile(src/'H12-measurements.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n,b in sorted(files.items()):z.writestr(n,b)
with zipfile.ZipFile(src/'H12-measurements.zip') as z:
    assert z.testzip() is None
    for n,b in files.items():assert z.read(n)==b
    print(len(z.namelist()),'verified entries')
