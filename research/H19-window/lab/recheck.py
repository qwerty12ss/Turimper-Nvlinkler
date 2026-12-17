"""Recompute the original KL and bit checks from the private local archive."""
from pathlib import Path
import tempfile,hashlib,tarfile,csv
import kl
w=Path(__file__).resolve().parents[1]
def read(n):return list(csv.DictReader(open(w/'data'/n)))
hashes={i['path']:i['sha256'] for i in read('checksums.csv')}
with tempfile.TemporaryDirectory(dir='/dev/shm') as root:
 kl.raw=Path(root)
 with tarfile.open(w/'private/numeric.tar.gz') as t:
    for item in t:
        assert item.isfile() and item.name in hashes
        t.extract(item,root,filter='data')
        assert hashlib.sha256((kl.raw/item.name).read_bytes()).hexdigest()==hashes.pop(item.name)
 assert not hashes
 for k in ('128','256','512'):
    for row in read(f'kl-a{k}.csv'):
        r=kl.compare(row['ref'],row['variant'])
        assert row=={key:str(val) for key,val in r.items()},(row,r)
    print(k,'checked',r['n'],r['positions'],r['same_bits'],r['max'])
