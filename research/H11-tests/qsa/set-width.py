"""Run between requests, on a private test engine with variant 11 installed."""
import json,argparse
from pathlib import Path
from install import TEST,STATE,CONTROL,make,validate
p=argparse.ArgumentParser()
p.add_argument('engine',type=Path)
p.add_argument('width',type=int)
p.add_argument('--audit',action='store_true')
a=p.parse_args()
e=a.engine.resolve()
assert e==TEST and not (e/CONTROL).is_symlink()
assert 11 in json.loads((e/STATE).read_text())['enabled']
assert a.width==0 or 16384<=a.width<=1048576
validate(e)
make(e/CONTROL,json.dumps(dict(min_width=a.width,audit=a.audit)).encode())
print('H11 QSA',e/CONTROL,(e/CONTROL).read_text())
