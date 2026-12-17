"""Generate an H17 overlay for one lab directory without modifying the input."""
import argparse,hashlib,json,os,shutil,subprocess,tempfile
from pathlib import Path
from src.render import render

HERE=Path(__file__).resolve().parent

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def validate(f,expected):
    if digest(f)!=expected:
        raise ValueError(f'Unexpected SHA256 for {f.name}')

def prepare(base,output,h,compile_cuda):
    base=base.resolve(strict=True)
    output=output.resolve()
    if not (base/'STOP').exists():
        raise ValueError('Expected stopped H15 laboratory')
    if output.exists() or output.is_relative_to(base) or output.is_relative_to(HERE):
        raise ValueError('Supply a new output directory outside both trees')
    fixed=json.loads((HERE/'inputs.json').read_text())
    src=h/'h12/cuda/policy/witness/span'
    for f,sha in fixed.pop('h12').items():
        validate(src/f,sha)
    cuda_hash=fixed.pop('generated_sha256')
    weights_hash=fixed.pop('weights_sha256')
    for f,sha in fixed.items():
        validate(base/f,sha)
    conf=json.loads((h/'h15/selected.json').read_text())
    if int((base/'option13').read_text())!=1 or int((base/'policy12').read_text())!=138 or int((base/'draft_mode').read_text())!=3:
        raise ValueError('Expected H15 p138 with option 1, D3')
    mode=conf['mode13']
    mode['variant17']=3
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/'overlay'
        stage.mkdir()
        (stage/'candidate.cu').write_text(render(src))
        validate(stage/'candidate.cu',cuda_hash)
        for f in ('all_0_3.npy','d7.py'):
            shutil.copyfile(HERE/'src'/f,stage/f)
        validate(stage/'all_0_3.npy',weights_hash)
        compile((stage/'d7.py').read_text(),'d7.py','exec')
        (stage/'mode13').write_text(json.dumps(mode)+'\n')
        if compile_cuda:
            nvcc=Path(os.getenv('CUDA_HOME','/usr/local/cuda-13.0'))/'bin/nvcc'
            subprocess.run([str(nvcc),'-Xcompiler','-fPIC','-O3','--shared','--cudart=shared','-std=c++17',
                '-arch=sm_75','-DH12_TEST=0','-Xptxas=-v','-I'+str(src),str(stage/'candidate.cu'),
                '-o',str(stage/'candidate.so')],check=True)
        stage.rename(output)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--h-root',type=Path,default=HERE.parent)
    parser.add_argument('--compile',action='store_true')
    a=parser.parse_args()
    prepare(a.base,a.output,a.h_root.resolve(),a.compile)
