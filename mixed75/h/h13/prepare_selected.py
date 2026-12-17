"""Build the accepted source delta without starting a service or writing to the base."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
src=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--compile',action='store_true')
    a=p.parse_args()
    base=a.base.resolve(strict=True)
    out=a.output.resolve()
    wanted=json.loads((src/'selected.json').read_text())
    for name,value in [('h12_pairmix.so','6ecc1d90c5576ceeb8fe6190d85da2fcbf708337c404b17ee63cbd89df509981'),
                       ('qsa12.so','4a784a29a57b0804168248e166aa95c71300fc176bec7166c9379bd188be748b')]:
        if (base/name).is_file() and hashlib.sha256((base/name).read_bytes()).hexdigest()!=value:
            print('Different ELF, verify SASS separately:',name,file=sys.stderr)
    subprocess.run([sys.executable,'-B',str(src/'overlay.py'),str(base),str(out)],check=True)
    for k in ('policy12','apc13-mode','mode13'):
        (out/k).write_text(json.dumps(wanted[k])+'\n')
    if a.compile:
        subprocess.run([os.environ.get('CXX','g++'),'-std=c++17','-O3','-Wall','-Wextra','-Werror','-fPIC','-shared',
             str(src/'resident/plan13.cpp'),'-o',str(out/'libplan13.so')],check=True)
        subprocess.run([os.environ.get('NVCC','nvcc'),'-O3','-std=c++17','-arch=sm_75','--cudart','shared','--shared',
             '-Xcompiler','-fPIC','resident13.cu','-o',str(out/'libresident13.so')],cwd=src/'resident',check=True)
    print('H13 delta only. Keep the matching H12 runtime, APC, graph selection and weights.')
if __name__=='__main__':
    os.umask(0o077)
    main()
