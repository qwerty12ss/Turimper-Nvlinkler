"""Store only the experiment's numeric arrays and CUPTI events. Never store client or server keys."""
import os,hashlib,tarfile,shutil,csv,stat
from pathlib import Path
w=Path(__file__).resolve().parents[1]
x=Path(os.environ['X'])
src=Path((w/'root').read_text().strip())
assert (x/'STOP').exists() and src.parent==Path('/dev/shm') and src.name.startswith('win19.') and src.is_dir() and src.resolve()==src
assert src.stat().st_uid==os.getuid() and stat.S_IMODE(src.stat().st_mode)==0o700
assert (x/'engine.log').resolve().parent==src and not any((x/'state'/k).exists() for k in ('key','h14-signing-key'))
archive=w/'private';archive.mkdir(mode=0o700,exist_ok=True)
events=archive/'events';events.mkdir(mode=0o700,exist_ok=True)
for path in src.iterdir():
 if path.is_file() and path.suffix in ('.events','.tsv','.clk') and path.name.startswith(('tracea','candidatea')):
    assert not path.is_symlink()
    shutil.copyfile(path,events/path.name)
assert len(list(events.glob('*.tsv')))==len(list(events.glob('*.clk')))==len(list(events.glob('*.events')))==10
hashes={}
with tarfile.open(archive/'numeric.tar.gz','w:gz',compresslevel=2) as t:
 for f in sorted(src.glob('aba*-fox-18')):
    if not (f/'0.lengths').exists():continue
    for name in ('ids.json','0.lengths','1.lengths','first.npy','0.raw','1.raw'):
        p=f/name
        assert p.is_file() and not p.is_symlink()
        k=str(p.relative_to(src))
        hashes[k]=hashlib.sha256(p.read_bytes()).hexdigest()
        t.add(p,arcname=k,recursive=False)
assert len(hashes)==72
with tarfile.open(archive/'numeric.tar.gz','r:gz') as t:
 assert {item.name:hashlib.sha256(t.extractfile(item).read()).hexdigest() for item in t}==hashes
with open(w/'data/checksums.csv','w') as stream:
 c=csv.writer(stream);c.writerow(['path','sha256']);c.writerows(hashes.items())
with (w/'data/capture.log').open('w') as stream:
 for line in (x/'engine.log').read_text(errors='replace').splitlines():
    if line.startswith(('Window18 ','H14 CUPTI ')) or 'via SHM/' in line:stream.write(line+'\n')
print('verified',len(hashes),'tensor files and',len(list(events.glob('*'))),'timing files')
