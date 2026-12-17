"""Install a verified candidate into a stopped isolated H12 round. Automatic rollback on install failure."""
from pathlib import Path
import tempfile,hashlib,os,sys,stat,csv,re,json,argparse,textwrap
D=Path(__file__).resolve().parent
LAB=D.parents[2]/'qwen4-35b-sm75-tp2-20261204/performance'
OPS=Path('.build/site/vllm/v1/attention/ops')
SRC=OPS/'triton_unified_attention.py'
AUX=OPS/'triton_attention_helpers.py'
FRESH=('libdatt12.so','datt12.py','datt12.choice')
def digest(blob):return hashlib.sha256(blob).hexdigest()
def patch(orig):
    a='    kernel_unified_attention[grid]('
    b='\n\n    if use_3d:\n        split_active_window = ('
    assert orig.count(a)==orig.count(b)==1 and 'datt12' not in orig and 'far11' not in orig
    i,j=orig.index(a),orig.index(b)
    hook="""    # H12D. Match only K7's 16-segment half KV, grouped SWA. Use the
    # native final reduction and keep all other Triton paths unchanged.
    _d12_done = False
    if (use_3d and q.shape == (8, 8, 128) and num_seqs == 1
            and num_segments == 16 and tile_size == 16 and num_kv_heads == 1
            and use_causal and not use_per_seq_causal and not use_mm_prefix
            and not use_rswa and not use_qq_bias and not use_alibi_slopes
            and output_scale is None and sinks is None and not (softcap > 0)
            and sliding_window_val == 2048 and chunk_lookback == -1
            and int(kv_quant_mode) == 0 and BLOCK_M == 16 and BLOCK_Q == 2):
        import datt12
        _d12_done = datt12.apply(q, k, v, block_table, seqused_k, cu_seqlens_q,
                                   segm_output_ptr, segm_max_ptr, segm_expsum_ptr, softmax_scale)
    if not _d12_done:
"""
    new=orig[:i]+hook+textwrap.indent(orig[i:j],'    ')+orig[j:]
    compile(new,'datt12-patched.py','exec')
    return new
def put(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as t:
        t.write(data)
        tmp=Path(t.name)
    tmp.chmod(0o600)
    tmp.replace(path)
def verify(e,requested):
    files=json.loads((D/'verified.json').read_text())
    for name in ('bench.py','build.sh','datt12.cu','datt12.py','libdatt12.so',SRC.name,AUX.name):
        f=e/OPS/name if name in (SRC.name,AUX.name) else D/name
        assert digest(f.read_bytes())==files[name],f
    checks={}
    with (D/'summary.csv').open() as f:
        for row in csv.DictReader(f):
            v=int(row['variant'])
            if v<10:continue
            if requested is not None and v!=requested:continue
            if int(row['cases'])<80 or int(row['pairs'])<9:continue
            if any(int(row[j]) for j in ('segm_bitdiff','l_bitdiff','max_bitdiff','output_bitdiff')):continue
            if int(row['wins'])<.8*int(row['pairs']) or float(row['saving_us'])<=0:continue
            checks.setdefault(v,{})[int(row['gpu'])]=float(row['saving_us'])
    winners={v:min(g.values()) for v,g in checks.items() if set(g)=={3,4}}
    if not winners:raise RuntimeError('No verified winner. Both ranks must pass the full micro suite and each win at least 80% of pairs.')
    return max(winners,key=winners.get),winners
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('engine',type=Path)
    parser.add_argument('--variant',type=int)
    parser.add_argument('--undo',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    e=args.engine.resolve()
    assert e.parent==LAB.resolve() and re.fullmatch('tp2-H12-round[1-9][0-9]?-engine-1216',e.name)
    assert (e/'STOP').is_file(), 'only a stopped copy is writable'
    mainfile=e/SRC
    store=e/'.datt12-before'
    for f in [mainfile,store,e/AUX,*[e/f for f in FRESH]]:
        assert f.resolve().is_relative_to(e) and not f.is_symlink() and f.resolve()==f
    if args.undo:
        old=(store/'original').read_bytes()
        manifest=json.loads((store/'manifest.json').read_text())
        assert digest(old)==manifest['original']
        for f,d in manifest['modified'].items():
            assert digest((e/f).read_bytes())==d,(f,'changed since install')
        if not args.dry_run:
            put(mainfile,old)
            for name in FRESH:(e/name).unlink()
            (store/'original').unlink()
            (store/'manifest.json').unlink()
            store.rmdir()
        print('H12D rollback',e.name,flush=True)
        return
    assert not store.exists() and not any((e/n).exists() for n in FRESH)
    variant,winners=verify(e,args.variant)
    before=mainfile.read_bytes()
    writes={n:(D/n).read_bytes() for n in FRESH[:-1]}
    writes[FRESH[-1]]=f'{variant}\n'.encode()
    writes[str(SRC)]=patch(before.decode()).encode()
    if not args.dry_run:
        store.mkdir(mode=0o700)
        put(store/'original',before)
        manifest=dict(original=digest(before),winner=variant,modified={f:digest(b) for f,b in writes.items()})
        put(store/'manifest.json',json.dumps(manifest,indent=2).encode())
        completed=[]
        try:
            for f,d in writes.items():
                put(e/f,d);completed.append(f)
        except BaseException:
            for f in completed:
                if f in FRESH:(e/f).unlink()
            raise
    print('H12D','dry-run' if args.dry_run else 'installed',variant,'worst-rank paired gain in us',winners)
if __name__=='__main__':main()
