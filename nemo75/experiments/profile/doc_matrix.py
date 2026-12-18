"""Paired ready-ID prefill timings and expert misses, separated by prompt size."""
from pathlib import Path
import json
import sys
a=json.loads(Path(__file__).with_name(sys.argv[1]+'.json').read_text())
for size in sorted({r['size'] for r in a}):
    print(size,end='   ')
    for alpha in sorted({r['alpha'] for r in a}):
        rows=[r for r in a if r['size']==size and r['alpha']==alpha]
        if not rows:continue
        speed=1000*size*len(rows)/sum(r['ttft_ms'] for r in rows)
        print(f"{alpha}/{len(rows)} {speed:.0f} ({min(r['tps'] for r in rows):.0f})",end='   ')
    print()
