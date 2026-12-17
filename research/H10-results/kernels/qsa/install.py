"""Install H10 opt-in paths in a separate *lab* copy. Never edit H9 or a production route."""
import argparse, ast, json, os, tempfile, shutil, hashlib
from pathlib import Path
src=Path(__file__).resolve().parent
perf=src.parent.parent
ap=argparse.ArgumentParser()
ap.add_argument('--target',type=Path,required=True)
ap.add_argument('--stage',choices=['6','7','both','restore'],required=True)
ap.add_argument('--prefill',choices=['onepass','stream','adaptive','off'])
ap.add_argument('--min-width',type=int)
ap.add_argument('--merge',choices=['hist','peerhist','peercub','off'])
ap.add_argument('--extra-rows',choices=[0,64,128],type=int)
ap.add_argument('--trace',action='store_true',help='Capture S graph with lab timing markers')
ap.add_argument('--dry-run',action='store_true')
args=ap.parse_args()
dst=args.target.resolve(strict=True)
if not dst.is_relative_to(perf) or 'h10' not in dst.relative_to(perf).as_posix().lower():
    raise SystemExit('Target must be a lab H10 copy under '+str(perf))
engine=dst/'.build/site/vllm'
index=engine/'models/qwen4_exp/nvidia/ops/qsa_indexer.py'
runner=engine/'v1/worker/gpu/model_runner.py'
wide=dst/'wide.py'
for f in (wide,index,runner,dst/'qsa10.py',dst/'libqsa10.so',dst/'qsa10.json'):
    if not f.resolve().is_relative_to(dst) or f.is_symlink():raise SystemExit('Unsafe target '+str(f))
if not (dst/'pre9.so').is_file():raise SystemExit('Needs H9-final')
config=dst/'qsa10.json'
opts=json.loads(config.read_text()) if config.exists() else dict(prefill='off',min_width=16384,merge='off',extra_rows=0)
if args.stage=='7' and (dst/'qsa10-mode.json').exists():
    current=json.loads((dst/'qsa10-mode.json').read_text())
    for key in ('prefill','extra_rows','min_width'):opts[key]=current[key]
if args.stage in ('6','both'):
    opts['prefill']=args.prefill or 'onepass'
    opts['min_width']=args.min_width or 16384
if args.stage in ('7','both'):
    opts['merge']=args.merge or 'hist'
    if args.extra_rows is not None:opts['extra_rows']=args.extra_rows
opts['trace']=args.trace
assert 4096<=opts['min_width']<=1048576
def replace(text,a,b):
    if text.count(a)!=1:raise RuntimeError('H9 code drift: '+a[:120])
    return text.replace(a,b)
def original(f):
    b=f.with_name(f.name+'.before-qsa10')
    if b.is_symlink():raise SystemExit('Unexpected backup symlink')
    if not b.exists():
        if not args.dry_run:shutil.copyfile(f,b)
        return f.read_text()
    return b.read_text()
def commit(f,data):
    if args.dry_run:return
    # Write a fresh inode even for a hardlinked working copy.
    with tempfile.NamedTemporaryFile(dir=f.parent,delete=False) as t:
        t.write(data.encode() if isinstance(data,str) else data)
        path=Path(t.name)
    os.replace(path,f)
hashfile=dst/'qsa10-digests.json'
files=[index,runner,wide]
if hashfile.exists():
    digests=json.loads(hashfile.read_text())
    for f in files:
        if digests[f.name]!=hashlib.sha256(f.read_bytes()).hexdigest():
            raise SystemExit('External change since installation. Preserve edits to '+str(f))
if args.stage=='restore':
    if not hashfile.exists():raise SystemExit('No prior installation')
    for f in files:commit(f,original(f))
    if not args.dry_run:
        for f in files:f.with_name(f.name+'.before-qsa10').unlink()
        for f in [hashfile,config,dst/'qsa10-mode.json',dst/'qsa10.py',dst/'libqsa10.so']:
            f.unlink(missing_ok=True)
    print('Restore completed',dst,'dry_run',args.dry_run)
    raise SystemExit(0)
x=original(index)
y=original(runner)
w=original(wide)
w=replace(w,"    print('H6 graph selected',mode,flush=True)", '    import qsa10\n    qsa10.configure(which)\n    print("H6 graph selected",mode,flush=True)')
w=replace(w,'def report():\n','def report():\n    import qsa10\n    qsa10.report()\n')
if args.stage in ('6','7','both'):
    # Keep baseline warmup calibration and mandatory fallback path.
    line='            prefill75.apply(q[query_slice],k_cache,page_table,visible_blocks[query_slice],logits,prefill75.order)'
    x=replace(x,line,'''            import k7_routes
            if (page_table.shape[0] == 1 and k7_routes.tag is not None
                    and k7_routes.pool.hot.live and token_topk == 2048 and compress_ratio == 4
                    and not os.getenv("HYBRID_SORT")):
                import qsa10
                if qsa10.try_prefill(q[query_slice],k_cache,page_table,visible_blocks[query_slice],
                                     logits,block_indices[query_slice],topk_workspace,prefill75.order):
                    continue
'''+line)
if opts['merge']!='off' or args.trace:
    x=replace(x,'        part=q.new_empty((8,512),dtype=torch.int64)','        import qsa10\n        part=qsa10.part_tensor(q)')
    x=replace(x,'        gathered=tp.all_gather(part,dim=0)\n        shard75.merge(gathered,block_indices)',
              '        qsa10.merge(tp,part,block_indices)')
    if args.trace:
        line='        shard75.half(q,k_cache,page_table,visible_blocks,z,page,tp.rank_in_group,*wide.last_keys,wide.tree)'
        x=replace(x,line,'        qsa10.mark(0)\n'+line+'\n        qsa10.mark(1)')
        x=replace(x,'        qsa10.merge(tp,part,block_indices)','        qsa10.mark(2)\n        qsa10.merge(tp,part,block_indices)')
    if opts['merge'].startswith('peer') or args.trace:
        y=replace(y,'            wide.init()\n','            wide.init()\n            import qsa10\n            qsa10.setup_link()\n')
if args.stage in ('6','7','both'):
    x=replace(x,'    shard_start = 0\n    shard_end = rows','    import qsa10\n    shard_start = 0\n    shard_end = rows')
    x=replace(x,'            shard_end = shard_start + shard_rows',
              '''            shard_end = shard_start + shard_rows
            if qsa10.EXTRA and group.world_size == 2 and rows == 4608 and logits_width >= qsa10.MIN_WIDTH:
                cut = 2304 + qsa10.EXTRA
                shard_start,shard_end = (0,cut) if group.rank_in_group==0 else (cut,rows)''')
    x=replace(x,'''        local_indices = block_indices[shard_start:shard_end]
        block_indices.copy_(group.all_gather(local_indices, dim=0))''',
              '''        if qsa10.EXTRA and group.world_size == 2 and rows == 4608 and logits_width >= qsa10.MIN_WIDTH:
            # Equal-size messages. The second rank pads on the left. Copy two
            # disjoint slices in logical order, omitting every padded index.
            n0 = 2304 + qsa10.EXTRA
            if group.rank_in_group==0:
                local_indices=block_indices[:n0]
            else:
                block_indices[rows-n0:n0].fill_(-1)
                local_indices=block_indices[-n0:]
            gathered=group.all_gather(local_indices,dim=0)
            block_indices[:n0].copy_(gathered[:n0])
            block_indices[n0:].copy_(gathered[-(rows-n0):])
        else:
            local_indices = block_indices[shard_start:shard_end]
            block_indices.copy_(group.all_gather(local_indices, dim=0))''')
mod=(src/'qsa10.py').read_text()
mod=replace(mod,'TRACE=False','TRACE='+str(args.trace))
mod=replace(mod,'MODE=1','MODE='+str({'onepass':1,'stream':2,'adaptive':3,'off':0}[opts['prefill']]))
mod=replace(mod,'MIN_WIDTH=16384','MIN_WIDTH='+str(opts['min_width']))
mod=replace(mod,"JOIN='hist'",'JOIN='+repr(opts['merge']))
for code in (mod,x,y,w):ast.parse(code)
for f,content in [(dst/'libqsa10.so',(src/'libqsa10.so').read_bytes()),(dst/'qsa10.py',mod),
                  (wide,w),(index,x),(runner,y),(dst/'qsa10-mode.json',json.dumps({k:opts[k] for k in ('prefill','min_width','extra_rows')})),(config,json.dumps(opts,indent=2)+'\n')]:
    commit(f,content)
commit(hashfile,json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
print('checked' if args.dry_run else 'installed',dst,opts)

