"""Preserve private outputs, event timings, parser inputs and manifests. Release own scratch RAM."""
from aggregate import *
import os,shutil
def main(d):
 root=Path((d/'root').read_text().strip())
 assert root.parent==Path('/dev/shm') and root.name.startswith('qnv.' if d==A else 'qnv2.')
 assert (d/('queue-a.log' if d==A else 'queue-b.log')).read_text().rstrip().endswith('rc=0')
 raw=d/'private'
 if (raw/'archived').exists():return
 dest=raw/'events';dest.mkdir(exist_ok=True)
 if not (raw/'long').exists():shutil.copytree(root/'long',raw/'long')
 for f in root.iterdir():
  if f.is_file() and f.suffix in ('.events','.clk','.tsv','.log'):shutil.copy2(f,dest/f.name)
 rows=[]
 for p in (d/'data').glob('kl*.csv'):
  for x in load(p):
   assert x['same_bits']==x['positions']==x['common']==x['n']==x['m'] and float(x['max'])==0 and not int(x['bad_argmax'])
   for tag in [x['ref'],x['variant']]:
    assert '/' not in tag and not tag.startswith('.')
    for f in (root/tag).glob('*.raw'):
     if f.name not in ('0.raw','1.raw'):continue
     rows.append(dict(file=str(f.relative_to(root)),size=f.stat().st_size,sha256=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()))
 rows=list({r['file']:r for r in rows}.values())
 if rows:save('audit-files-'+('A' if d==A else 'B'),rows)
 for r in rows:
  p=root/r['file'];assert p.is_file() and not p.is_symlink() and p.stat().st_size==r['size']
  p.unlink()
 (raw/'archived').touch()
 print(d.name,len(rows),sum(int(r['size']) for r in rows))
if __name__=='__main__':main(A if sys.argv[1]=='A' else B)
