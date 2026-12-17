"""Atomically change QSA PP options BETWEEN requests. Merge is capture-time."""
from pathlib import Path
import argparse, tempfile, os, json
ap=argparse.ArgumentParser()
ap.add_argument('--target',type=Path,required=True)
ap.add_argument('--prefill',choices=['onepass','stream','adaptive','off'],required=True)
ap.add_argument('--min-width',type=int,default=16384)
ap.add_argument('--extra-rows',choices=[0,64,128],type=int,default=0)
ap.add_argument('--audit',action='store_true')
a=ap.parse_args()
assert 4096<=a.min_width<=1048576
dst=a.target.resolve(strict=True)
perf=Path(__file__).resolve().parent.parent.parent
assert dst.is_relative_to(perf) and 'h10' in str(dst.relative_to(perf)).lower() and (dst/'qsa10.json').is_file()
payload=dict(prefill=a.prefill,min_width=a.min_width,extra_rows=a.extra_rows,audit=a.audit)
with tempfile.NamedTemporaryFile(mode='w',dir=dst,delete=False) as t:
    json.dump(payload,t)
os.replace(t.name,dst/'qsa10-mode.json')
print('Next request',payload)

