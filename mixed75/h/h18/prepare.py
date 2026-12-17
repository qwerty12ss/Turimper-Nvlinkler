"""Generate an H18 lab overlay from a stopped approved H15 tree and H17 sources."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,os,shutil,subprocess,tempfile
here=Path(__file__).resolve().parent
def check(file,expected):
    if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
        raise ValueError('incompatible input: '+file.name)
def prepare(base,output,h,compile_cuda):
    base=base.resolve(strict=True)
    output=output.resolve()
    prior=h/'h17'
    if not (base/'STOP').exists() or output.exists() or any(output.is_relative_to(p) for p in (here,base,prior)):
        raise ValueError('need a stopped lab and a fresh output directory')
    fixed=json.loads((prior/'inputs.json').read_text())
    src=h/'h12/cuda/policy/witness/span'
    for f,sha in fixed.pop('h12').items():check(src/f,sha)
    cuda_hash=fixed.pop('generated_sha256')
    weights_hash=fixed.pop('weights_sha256')
    for f,sha in fixed.items():check(base/f,sha)
    check(base/'session14.py','8986073d9bee3fe834d52c6e8c3ba7360bfd465bc12ed1d76bce80d6b624c9af')
    if any(int((base/f).read_text())!=n for f,n in [('option13',1),('policy12',138),('draft_mode',3)]):
        raise ValueError('need option 1, p138, D3')
    mode=json.loads((h/'h15/selected.json').read_text())['mode13']
    mode['variant17']=3
    spec=importlib.util.spec_from_file_location('render17',prior/'src/render.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    code=module.render(src)
    if hashlib.sha256(code.encode()).hexdigest()!=cuda_hash:raise ValueError('H17 CUDA mismatch')
    anchor='extern "C" int read17(void *host){'
    if code.count(anchor)!=1:raise ValueError('unknown H17 ABI')
    code=code.replace(anchor,(here/'src/restore.inc').read_text()+'\n'+anchor)
    output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/'overlay'
        stage.mkdir()
        (stage/'candidate.cu').write_text(code)
        check(stage/'candidate.cu','96469f2eb7fd28e417e8d1dd2be5457e8f30426a658f24ae5f5d5a184a046f52')
        shutil.copyfile(prior/'src/all_0_3.npy',stage/'all_0_3.npy')
        check(stage/'all_0_3.npy',weights_hash)
        for f in ('bank18.py','d7.py','session14.py','transfer18.py'):
            shutil.copyfile(here/'src'/f,stage/f)
            compile((stage/f).read_text(),f,'exec')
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
    parser.add_argument('--h-root',type=Path,default=here.parent)
    parser.add_argument('--compile',action='store_true')
    a=parser.parse_args()
    prepare(a.base,a.output,a.h_root.resolve(),a.compile)
