"""Start the opt-in SM75 D, H, H-strict, H5, H9 or H10 profile on loopback. Paths are explicit."""
import argparse, json, os, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
from repack import sha
from extract import HERE

def main():
    parser = argparse.ArgumentParser()
    for name in ('target','draft','packs'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--build', type=Path, default=HERE/'.build')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--benchmark',action='store_true',help='allow a full 512K input plus output')
    parser.add_argument('--check',action='store_true',help='verify input packs and command without starting vLLM')
    args=parser.parse_args()
    root=args.build.resolve()
    if Path((root/'runtime').read_text().strip())!=root/'.build':
        raise ValueError('Rebuild after moving the installation')
    packs=args.packs.resolve()
    for name,digest in json.loads((HERE/'packs.json').read_text()).items():
        if sha(packs/name)!=digest:
            raise ValueError('Bad pack file '+name)
    sys.path.insert(0,str(root))
    from launch import launch
    for model in (args.target,args.draft):
        if not (model/'config.json').is_file(): raise FileNotFoundError(model)
    cfg=SimpleNamespace(context=512,arm='B',target=args.target.resolve(),draft=args.draft.resolve())
    state=Path(tempfile.mkdtemp(prefix='state-',dir=root))
    key=os.environ.get('VLLM_API_KEY')
    if not key and not args.check: raise ValueError('Export VLLM_API_KEY')
    cmd,env=launch(cfg,state,args.port,key or 'dry-run')
    settings=json.loads((state/'env.json').read_text())
    settings.update(HYBRID_CLOCK='0',HYBRID_PRECOUNTS='0',HYBRID_CHECK_CACHE='0',KV_BYTES='3770000000')
    env.update(settings,MIXED75_PACKS=str(packs))
    env.pop('EXPERT_MAP_DB',None)
    (state/'env.json').write_text(json.dumps(settings,indent=2))
    length=546816 if args.benchmark else 524288
    for flag,value in {
        '--max-model-len':str(length),
        '--kv-cache-memory-bytes':settings['KV_BYTES'],
        '--limit-mm-per-prompt':json.dumps(dict(image=length,video=0,audio=0)),
    }.items():cmd[cmd.index(flag)+1]=value
    cmd.extend(['--enable-auto-tool-choice','--tool-call-parser','qwen4',
                '--enable-force-include-usage','--reasoning-effort-map',
                '{"minimal":"low","medium":"high","max":"xhigh"}'])
    version = 'H' if (root/'hcfast.py').is_file() else 'D'
    if version == 'H':
        for name in ('hc75.so', 'libdelta.so'):
            if not (root/name).is_file():
                raise FileNotFoundError(root/name)
    if (root / 'repeat75.py').is_file() or '--no-enable-prefix-caching' in cmd or (root / 'route75.so').exists():
        enabled = '--enable-prefix-caching' in cmd
        disabled = '--no-enable-prefix-caching' in cmd
        h5 = (root / 'route75.so').is_file()
        if version != 'H' or enabled == disabled or enabled != h5:
            raise ValueError('H-strict needs APC off. H5 needs APC on and route75.so')
        for name in ('repeat75.py', 'stable.so'):
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
        if h5:
            ops = root / '.build/site/vllm/models/qwen4_exp/nvidia/ops'
            extension = ops / 'qwen4_sm75_qsa_paged.so'
            if not extension.is_file():
                raise FileNotFoundError(extension)
            if 'prepare_joint' not in (root/'mixed.py').read_text() or 'pair75' not in (ops/'qsa_sm75_paged.py').read_text():
                raise ValueError('Incomplete H5 overlay')
        version = 'H5 + APC' if h5 else 'H-strict'
        h9 = ('pre9.so', 'pipeline9.so', 'refresh9.so', 'select9.py', 'qwen4_sm75_gdn.py')
        if any((root/name).exists() for name in h9):
            if not h5:
                raise ValueError('H9 requires the H5 + APC base')
            for name in (*h9, 'tree7.so', 'head7.so', 'online.so', 'offsets.so', 'ready.so',
                         'shard.so', 'addr75.py', 'reset75.py', 'shard75.py', 'index7.py',
                         'map0.bin', 'map1.bin', 'd7.py', 'method7'):
                if not (root/name).is_file() or not (root/name).stat().st_size:
                    raise FileNotFoundError(root/name)
            if (root/'method7').read_text().strip() != '-1' or 'wide.activate(' not in (root/'rev2/k7_routes.py').read_text():
                raise ValueError('Incomplete H9 serving overlay')
            version = 'H9 + APC'
    h10 = ('p7.py', 'libp7.so', 'd3_adapter.py', 'd3_k7.so', 'draft_fit.bin')
    if any((root/name).exists() for name in h10):
        if version != 'H9 + APC':
            raise ValueError('H10 requires H9 with APC')
        for name in h10:
            if not (root/name).is_file() or not (root/name).stat().st_size:
                raise FileNotFoundError(root/name)
        if (sha(root/'draft_fit.bin') != '89dc8bfe0aef4b19fbdeb6ee80ad09aaa1779cfd5e73f8a33f79b4ef75be2fb9'
                or 'S_FROM = 262144' not in (root/'p7.py').read_text()
                or 'p7.graph(len(request.prefill_token_ids))' not in (root/'rev2/k7_routes.py').read_text()
                or 'd3_adapter' not in (root/'d7.py').read_text()):
            raise ValueError('Incomplete H10 serving overlay')
        version = 'H10 + APC'
    print(f'SM75 {version}, TP2, K7, 3072 NVFP4, separate SiLU, max_model_len',length,flush=True)
    if args.check:return
    os.chdir(root/'rev2')
    os.execvpe(cmd[0],cmd,env)

if __name__=='__main__':
    os.umask(0o077)
    main()
