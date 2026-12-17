"""Reconstruct the R6 code delta for a matching, stopped H10 laboratory tree.
Only the changed files are written, always under a new directory. No model or service.
"""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, os, shutil, subprocess, sysconfig, zlib

here = Path(__file__).resolve().parent
spec = json.loads((here / 'overlay.json').read_text())
cuda = Path(os.environ.get('CUDA_HOME', '/usr/local/cuda-13.0'))
seppia = Path(os.environ.get('SEPPIA_SRC', here.parents[2] / '.build/seppia/src'))
torch = Path(os.environ.get('TORCH_DIR', Path(sysconfig.get_path('purelib')) / 'torch'))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stage(base, out):
    if out == base or base in out.parents:
        raise ValueError('Output must be outside the reference tree')
    out.mkdir(parents=True, exist_ok=False)
    for name, (old, _) in spec['files'].items():
        src, dst = base/name, out/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if old is not None:
            if digest(src) != old:
                raise ValueError('H10 mismatch ' + name)
            shutil.copyfile(src, dst)
        if not old or (here/'add'/name).is_file():
            if name == 'lexicon21.u8':
                dst.write_bytes(zlib.decompress((here/'lexicon21.zlib').read_bytes()))
            else:
                shutil.copyfile(here/'add'/name.removeprefix('.build/site/'), dst)
                if name == 'scale11.py':  # Preserve the lab snapshot's extra final LF.
                    dst.write_bytes(dst.read_bytes()+b'\n')
    subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(here/'engine.patch')],cwd=out,check=True)
    for name, (_, new) in spec['files'].items():
        if digest(out/name) != new:
            raise ValueError('Patched file mismatch ' + name)
        if name.endswith('.py'):
            compile((out/name).read_bytes(), name, 'exec')
    print('Verified source/config files:',len(spec['files']),flush=True)

def build(item):
    dest, entry = item
    src = here/'cuda'/entry['src']
    target = args.output/dest
    target.parent.mkdir(exist_ok=True,parents=True)
    cmd = [str(cuda/'bin/nvcc'),'-arch=sm_75','-O3','-Xcompiler=-fPIC','--threads','2',
           '-Xptxas=-v','--shared','--cudart=shared',src.name,'-o',str(target)]
    if src.name == 'pipeline12b.cu':
        cmd += ['-std=c++20','-DTORCH_EXTENSION_NAME=pipeline12b','-DTORCH_API_INCLUDE_EXTENSION_H',
                '-isystem',str(torch/'include'),'-isystem',str(torch/'include/torch/csrc/api/include'),
                '-isystem',sysconfig.get_path('include'),'-D__CUDA_NO_HALF_OPERATORS__',
                '-D__CUDA_NO_HALF_CONVERSIONS__','-D__CUDA_NO_BFLOAT16_CONVERSIONS__',
                '-D__CUDA_NO_HALF2_OPERATORS__','--expt-relaxed-constexpr','-DQWEN4_SM75_GDN_COLS=1',
                '-L'+str(torch/'lib'),'-lc10','-lc10_cuda','-ltorch_cpu','-ltorch_cuda','-ltorch','-ltorch_python']
    else:
        cmd += ['-std=c++17']
        if src.name == 'keep8.cu':
            cmd += ['-I'+str(seppia)]
        if src.name == 'tree20.cu':
            cmd += ['-DH12_TEST=0']
        if src.name == 'scale11.cu':
            cmd += ['--ftz=false','--fmad=false','--prec-div=true']
        if entry['src'].startswith('h11/qsa/'):
            if src.name == "retry11.cu":
                # Preserve the old run11 export. Active tail dispatch lives in tail11.so.
                cmd.insert(cmd.index(src.name), "rejected-wmma.cu")
            cmd += ['-Xlinker','-rpath','-Xlinker',str(cuda/'lib64')]
    subprocess.run(cmd,cwd=src.parent,check=True)
    print('built', dest,flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('h10',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--jobs',type=int,default=2)
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    stage(args.h10.resolve(strict=True),args.output)
    if args.compile:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(build,spec['libraries'].items()))
