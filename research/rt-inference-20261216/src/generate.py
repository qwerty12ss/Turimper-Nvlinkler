from pathlib import Path
import hashlib
def verified(p,sha):
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha
p='../H12-short/kernels/pairmix.cu'
verified(p,'b974be63a0a9c5e52c6014fe7934f4721ffc65265e826c3f2ba51eb286ab366f')
root=Path('../qwen4-35b-sm75-tp2-20261204/performance')
so=root/'tp2-H12-round6-engine-1216/h12_pairmix.so'
verified(so,'6ecc1d90c5576ceeb8fe6190d85da2fcbf708337c404b17ee63cbd89df509981')
s=Path(p).read_text().split('extern "C" int paired13')[0]
s=s.replace('namespace h13', 'namespace lab13').replace('half* act,half* raw,const half* table){\n constexpr int S=4','half* act,half* raw,const half* table, int start){\n constexpr int S=4')
s=s.replace('blockIdx.x/4','blockIdx.y').replace('blockIdx.x%4','blockIdx.x+start')
s=s.replace(' if(raw){',' if constexpr(M==3){').replace('raw[row*512+col+256]=up;', 'raw[row*512+col+256]=up; return;')
s=s.replace('act[row*256+dst]=exact_activation<M>','act[row*256+dst]=M==4?gate:exact_activation<M>')
assert s.count('blockIdx.x+start')==2 and 'int start' in s and s.count('M==3')==1
Path('build/split.h').write_text(s+'}\n')
