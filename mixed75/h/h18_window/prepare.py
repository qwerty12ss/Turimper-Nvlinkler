"""Generate a separate delta over the precise local H15 lab files."""
import argparse,hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('base',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--h12',type=Path,default=D.parent/'h12')
    parser.add_argument('--context',type=int,choices=(128,256,512),required=True)
    parser.add_argument('--compile',action='store_true')
    ns=parser.parse_args()
    base=ns.base.resolve()
    out=ns.output.resolve()
    if out.exists() or out.is_relative_to(base) or out.is_relative_to(D):
        raise SystemExit('Choose a new directory outside the package and base')
    inp=json.loads((D/'inputs.json').read_text())
    built=json.loads((D/'outputs.json').read_text())
    for k,v in inp.items():
        if sha(base/k)!=v:raise ValueError('H15 input differs: '+k)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'files'
        for f in built:
            dst=stage/f
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile((base if f in inp else D/'src')/f,dst)
        subprocess.run(['patch','--batch','--fuzz=0','-p1','-i',str(D/'engine.patch')],cwd=stage,check=True)
        for k,v in built.items():
            if sha(stage/k)!=v:raise ValueError('unexpected generated file '+k)
            if k.endswith('.py'):compile((stage/k).read_text(),k,'exec')
        (stage/'which6').write_text('B' if ns.context==128 else 'S')
        if ns.compile:
            cuda=ns.h12.resolve()/'cuda'
            old=(cuda/'hc/next/alt.cu').read_text()
            prefix=old[:old.index('template<int MODE,bool FP32,int PARTS')]
            (Path(tmp)/'alt18.cuh').write_text(prefix)
            for name in ('head','fuse'):
                subprocess.run(['/usr/local/cuda-13.0/bin/nvcc','-I',tmp,'-I',str(cuda/'draftmath'),'-Xcompiler','-fPIC','-O3','--shared','--cudart=shared','-std=c++17','-arch=sm_75','-Xptxas=-v',str(D/'src'/(name+'.cu')),'-o',str(stage/(name+'18.so'))],check=True)
        stage.rename(out)
if __name__=='__main__':main()
