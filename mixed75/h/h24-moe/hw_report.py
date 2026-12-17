"""Offline align tu10x hardware metrics and per-worker CUDA Events using the H15 parser."""
from pathlib import Path
import os,json,subprocess,csv,sys
from stage import W as Z,U
reports=Path(os.environ["E"]).parent/"reports"
assert __debug__
os.environ['H13_FREQ']='3000'
ns=Z.parent/'tp2-ncu-5-1214/ncu/opt/nvidia/nsight-compute/2025.3.1/host/target-linux-x64/nsys'
parser=reports/'H15-audit/metrics/parse9.py'
code=parser.read_text().replace('assert len(inputs) in (4,5,8,9)','assert len(inputs)==2')
# Keep the independently recorded CUDA event durations when a sampled
# trace ends early. Skip counter claims for that row, retaining coverage.
skip="print('incomplete sample series',row['tag'],r); continue"
assert code.count(skip)==1
code=code.replace(skip,"print('incomplete sample series',row['tag'],r)")
code=code.replace('reliable=bool(finish and','reliable=bool(times[0]<start<origin+round(ms["unpack"]*1e6)<times[-1] and finish and')
local={'__file__':str(parser),'__name__':'parser'}
exec(compile(code,str(parser),'exec'),local)
raw=Path((U/'root').read_text())
assert raw.parent==Path('/dev/shm')
out=Path('hardware')
out.mkdir(exist_ok=True)
for path in sorted(raw.glob('hw-bits*')):
    tag=path.name[3:]
    if sys.argv[1:] and tag not in sys.argv[1:]:continue
    dest=out/tag
    if (dest/'subphases.csv').exists():continue
    if not (path/'metrics.nsys-rep').is_file():
        print('Missing metrics file',tag);continue
    records=[json.loads(line) for line in (U/'results'/tag/'results.jsonl').read_text().splitlines()]
    assert len(records)==2
    for rank in [0,1]:
        workers=[json.loads(line) for line in (Z/f'time13-{rank}.jsonl').read_text().splitlines()]
        for r in records:
            worker,=[w for w in workers if w.get('name')==r['tag']]
            r[f'gpu{rank}']=worker
    dest.mkdir(exist_ok=True)
    (path/'rows.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    if not (path/'parquet').exists():
        env=dict(os.environ,TMPDIR=str(path),HOME=str(path),XDG_CACHE_HOME=str(path/'cache'))
        with (path/'export.log').open('wb') as f:
            subprocess.run([str(ns),'export','-t','parquetdir','-o',str(path/'parquet'),str(path/'metrics.nsys-rep')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    local['analyze'](path/'parquet',path/'rows.jsonl',dest)
groups=[]
for p in sorted(out.glob('*/phases.csv')):
    with p.open() as f:
        for r in csv.DictReader(f):
            if r['phase'] in ['prefill','prepare','entry','handoff','logits_pick','first_draft','first_verify','first_window','decode_steady','decode','worker_ttft','unpack']:
                groups.append({k:r.get(k) for k in ('tag','gpu','cached','phase','ms','usable','error_bound_us','coverage_pct','sm_active','sm_issue','tensor_or_fp16','warps','dram_read','dram_write','dram_sum','nv_rx_req','nv_rx_res','nv_tx_req','nv_tx_res','pcie_rx','pcie_tx')})
if groups:local['save'](out/'tp2.csv',groups)
