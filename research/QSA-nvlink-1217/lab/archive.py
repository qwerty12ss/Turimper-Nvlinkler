"""Portable report and checks, excluding model data, text outputs, auth and unfiltered process logs."""
from aggregate import *
import zipfile,re,stat
def main():
 target=A.with_suffix('.zip')
 manifest=[]
 allowed={'.py','.sh','.csv','.html','.js','.md','.sha256'}
 def paths(d):
  for p in (list(d.glob('*.md'))+list(d.glob('*.html'))+list(d.glob('*.sh'))+list((d/'summary').glob('*.csv'))+
            list((d/'data').rglob('*.csv'))+list((d/'lab').glob('*'))+list((d/'data').glob('*.sha256'))+list((d/'data').glob('capture-*.log'))+list((d/'data').glob('host-*.txt'))+list((d/'data').glob('metrics*/names.json'))):
   if p.is_file() and not p.is_symlink() and (p.suffix in allowed or p.parent.parent==d or p.name=='names.json'):yield p
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=7) as z:
  for d in (A,B):
   for p in sorted(paths(d)):
    name=p.relative_to(A.parent).as_posix()
    s=p.read_bytes()
    assert not re.search(b'Bearer [a-zA-Z0-9_-]{20,}|x-h14-session: v1[.][0-9]{10}[.]',s)
    manifest.append(hashlib.sha256(s).hexdigest()+'  '+name)
    z.writestr(name,s)
  z.writestr('SHA256SUMS','\n'.join(manifest)+'\n')
 with zipfile.ZipFile(target) as z:
  assert z.testzip() is None
  files=set(z.namelist())
  for n in files:
   if not n.endswith(('.md','.html')) or n.endswith('/lab/view.html'):continue
   text=z.read(n).decode()
   for ref in (re.findall(r'\]\(([^ )]+)\)',text) if n.endswith('.md') else re.findall('href="([^"]+)"',text)):
    if ref.startswith(('https:','http:','#')):continue
    dest=(Path(n).parent/ref).as_posix()
    import posixpath
    assert posixpath.normpath(dest) in files,(n,ref)
  for line in z.read('SHA256SUMS').decode().splitlines():
   sha,name=line.split('  ',1)
   assert sha==hashlib.sha256(z.read(name)).hexdigest()
 print('verified',len(files),'files',target.stat().st_size,'bytes',hashlib.sha256(target.read_bytes()).hexdigest())
if __name__=='__main__':main()
