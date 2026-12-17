"""Generate H17 plus opt-in scan and index changes, without editing the input lab."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile

ROOT = Path(__file__).resolve().parent
INDEX = '.build/site/vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py'
PINNED = {
    'active14.py': '0687e84045aad78e95ac3d7a6d7fcb1d0763978ffaa8919609b334747939caee',
    'gdn14.py': '94b0aa7b7d7d6814fd6f9c24ae85762fb86c144f242bf3ca14d4fd9d1eb4014c',
    'pipeline14.so': 'bcee77ac56db17555646e1b91563acfb6bf8c827ccda4aaff891a6499c36d98a',
    'qsa14_01.so': 'f1a860363457ffef98e73a7900497de5d87c1c79fb8e20d88edb17f32966973c',
    'pre9.so': 'b5330bc6d40376ddd05cb5a69831a1fe3909bb9ba915c0e85c131c4bedaaec3f',
    '.build/libprefill.so': '6977a6f58857a111c52907981d44abab06b4a76b5a8cd888bbe628893b29d75b',
    INDEX: '2b631f37455e114a336b86bdc681aad3860bc0488c301fc7bd05d5943a79a9ea',
}

def patch(base, dst, file, pairs):
    text = (base/file).read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f'Unexpected pattern in {file}')
        text = text.replace(old, new)
    compile(text, file, 'exec')
    (dst/file).parent.mkdir(exist_ok=True, parents=True)
    (dst/file).write_text(text)

def prepare(base, dst, h, h17):
    base = base.resolve(strict=True)
    dst = dst.resolve()
    if not (base/'STOP').is_file() or dst.exists() or dst.is_relative_to(base):
        raise ValueError('Specify a stopped H15 laboratory and a new output directory outside it')
    for f, digest in PINNED.items():
        if hashlib.sha256((base/f).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Input checksum mismatch for {f}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp)/'overlay'
        subprocess.run([sys.executable,'-B',str(h17/'prepare.py'),str(base),str(stage),
                        '--h-root',str(h),'--compile'],check=True)
        subprocess.run(['bash',str(ROOT/'src/build.sh'),str(h/'h14/src/qsa'),
                        str(Path(tmp)/'cuda')],check=True)
        for f in ('pp17_index.so','pp17_scan.so'):
            shutil.copyfile(Path(tmp)/'cuda'/f,stage/f)
        shutil.copyfile(ROOT/'src/pp17.py',stage/'pp17.py')
        patch(base,stage,'active14.py',[
            ('import layout\n','import layout\nimport pp17\n'),
            ('def begin(p,b,n,c,r,scheduler,cfg):','def begin(p,b,n,c,r,scheduler,cfg):\n    pp17.begin(cfg)'),
            ('def finish(p,b,rec):','def finish(p,b,rec):\n    pp17.finish()')])
        loc = '            return getattr(pipeline14,f.__name__)(*a,**kw)'
        patch(base,stage,'gdn14.py',[(loc,'''            import pp17
            result = pp17.scan(f.__name__, a, kw)
            if result is not None:
                return result
'''+loc)])
        loc='                if qsa10.try_prefill(q[query_slice],k_cache,page_table,visible_blocks[query_slice],'
        patch(base,stage,INDEX,[(loc,'''                if rows == 4608 and prefill75.mode == 1 and qsa10.MODE == 0:
                    import pp17, select9
                    if pp17.select(q[query_slice], k_cache, page_table, visible_blocks[query_slice],
                                   logits, block_indices[query_slice], topk_workspace,
                                   prefill75.order, qsa10._h11_width, select9.choose):
                        continue
'''+loc)])
        cfg=json.loads((stage/'mode13').read_text())
        cfg['prefill17']=0
        (stage/'mode13').write_text(json.dumps(cfg,indent=2)+'\n')
        stage.rename(dst)

if __name__ == '__main__':
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('base',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--h-root',type=Path,default=ROOT.parent)
    ap.add_argument('--h17',type=Path)
    args=ap.parse_args()
    h=args.h_root.resolve()
    prepare(args.base,args.output,h,args.h17.resolve() if args.h17 else h/'h17')
