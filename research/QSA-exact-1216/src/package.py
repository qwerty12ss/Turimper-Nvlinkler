"""Public subset only. No raw requests, private inputs, binaries, or session files."""
from pathlib import Path
import os,hashlib,zipfile
p=Path(__file__).resolve().parents[1]
assert p.name=='QSA-exact-1216'
files=[p/v for v in ['README.md','REPLAY.md','DESIGN.md','METHODS.md','integration.patch','start.sh','start-next.sh','aux.sh']]
for d in ['src','lab']:
 files.extend(f for f in (p/d).iterdir() if f.is_file() and f.suffix in ('.py','.sh','.cpp','.cu','.cuh'))
for pat in ('*.csv','*.sha256','graphs-*.log','route.json','pauses.log'):
 files.extend((p/'data').glob(pat))
files=sorted(set(files))
assert all(f.is_file() and not f.is_symlink() and f.resolve().is_relative_to(p) for f in files)
def line(f):return hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(p))+'\n'
manifest=p/'CHECKSUMS.sha256'
manifest.write_text(''.join(map(line,files)))
files.append(manifest)
out=p.with_suffix('.zip')
tmp=p.with_suffix('.zip.next')
assert not tmp.exists()
with zipfile.ZipFile(tmp,'x',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
 for f in files:z.write(f,str(f.relative_to(p.parent)))
with zipfile.ZipFile(tmp) as z:
 assert z.testzip() is None and len(z.namelist())==len(files)
 for name in z.namelist():
  assert not any(w in name for w in ('/private/','/results/','/build/','/state/','/root','/salt','__pycache__','.npz','.raw'))
  assert b'Bearer '+bytes([101,121,74]) not in z.read(name)
os.replace(tmp,out)
print(out,len(files),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
