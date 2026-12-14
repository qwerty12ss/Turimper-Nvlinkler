"""Install D in a separate directory after the main SM75 build."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
from extract import HERE, mask

ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import prepare

def validate():
    ids=mask()
    conf=json.loads((HERE/'engine/mix.json').read_text())
    assert conf['ids']==ids and conf['pct']==30 and conf['fp8slots']==6912
    profile=json.loads((HERE/'engine/profiles/512.json').read_text())
    a,b=profile['prefill'],profile['decode']
    assert sum(a['cap'])==7168 and sum(b['cap'])==6912
    for i,selected in enumerate(ids):
        order=a['order'][i]
        seed=b['seed'][i]
        assert sorted(order)==list(range(256))
        assert not set(order[:a['cap'][i]]) & set(selected)
        assert not set(seed)&set(selected)
        assert len(set(seed))==len(seed)==b['cap'][i]
    print('Map, profile and seeds OK')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=HERE/'.build')
    args=parser.parse_args()
    dst=args.out.resolve()
    validate()
    base=ROOT/'.build'
    site=base/'site'
    if not (base/'libstage.so').exists():
        raise SystemExit('Run the root SM75 build.sh first')
    patched=prepare.patch_files(site/'vllm',HERE,'overlay',accept_final=True)
    print('Verified',len(patched),'additional vLLM files')
    if dst.exists():
        raise SystemExit('Choose a new --out directory')
    dst.mkdir(mode=0o700,parents=True)
    lib=dst/'.build'
    lib.mkdir()
    prepare.write_overlay(site/'vllm',lib/'site',patched)
    for name in ['coop75','paged','precache','prefill','stage','transfer']:
        shutil.copy2(base/f'lib{name}.so',lib)
    for name in ['block_clock','check_projection','coop75','paged75','placement','pre_counts','q4_mem','record_hum','rope_ram','transfer','warm']:
        shutil.copy2(ROOT/(name+'.py'),dst)
    shutil.copytree(HERE/'engine',dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for src in dst.glob('*.py'):
        compile(src.read_bytes(),str(src),'exec')
    nvcc=os.getenv('NVCC') or str(Path(os.getenv('CUDA_HOME','/usr/local/cuda'))/'bin/nvcc')
    for target,files in [
        (dst/'fast.so',['fast.cu']),
        (lib/'libtree75.so',['shadow.cu']),
        (lib/'tiny75.so',['skinny.cu']),
        (lib/'mask75.so',['route_mask.cu']),
        (lib/'liboverlap.so',['overlap.cu','split.cu']),
        (dst/'libmixed2.so',['w2.cu'])]:
        print('Building',target.name,flush=True)
        subprocess.run([nvcc,'-arch=sm_75','-std=c++17','-O3','-Xcompiler','-fPIC',
                        '--shared','--cudart=shared',*files,'-o',str(target)],cwd=HERE/'kernels',check=True)
    (dst/'runtime').write_text(str(lib)+'\n')
    print('Ready',dst)
if __name__=='__main__':
    os.umask(0o077)
    main()
