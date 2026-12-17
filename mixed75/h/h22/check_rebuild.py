"""Whitelist only nvcc's temporary translation-unit ID in the host symbol strings."""
import hashlib,os,re,subprocess,sys
from pathlib import Path
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
nv=Path(os.environ['NV'])/'bin'
bindir=Path('/opt/vllm-2080ti/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin')
env=dict(os.environ,PATH=f"{nv}:{bindir}:"+os.environ['PATH'])
old,new=map(Path,sys.argv[1:])
def corrected(path):
    raw=path.read_bytes()
    assert raw.startswith(b'\x7fELF')
    pattern=rb'\x00tmpxft_[a-f0-9]{8}_00000000-6_h22\.cudafe1\.cpp\x00'
    norm,n=re.subn(pattern,b'@translation-unit@',raw)
    assert n==1
    sass=subprocess.check_output([nv/'cuobjdump','--dump-sass',path],env=env)
    assert b'code for sm_75' in sass and len(sass)>10000
    return norm,sass
a,b=corrected(old)
c,d=corrected(new)
assert a==c and b==d
print('host and device image with normalized temporary name',hashlib.sha256(a).hexdigest())
print('sm75 SASS',hashlib.sha256(b).hexdigest())
