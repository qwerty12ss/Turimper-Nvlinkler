from pathlib import Path
import os
src=Path(os.environ['Q']).read_text()
a=src.index('template <int KV_FORMAT, bool RETURN_LSE>')
b=src.index('}  // namespace',a)
src=src[a:b].replace('qsa_sparse_paged_gqa_splitk_wmma_kernel','grouped')
beg=src.index('if constexpr (KV_FORMAT == 3)')
end=src.index('// 3. online softmax',beg)
x=src[beg:end].replace('const int d0 = (tid & 3) * 64;', 'const int d0 = (tid & 3) * 16;').replace('ii^(tid&3)','ii*4+(tid&3)*0')
assert x.count('ii*4')==4
src=src[:beg]+x+src[end:]
for mode in ('a1','a2'):
    code=src
    if mode=='a2':
        a=code.index('uint4 raw[4];',code.index('uint4 raw[4];')+1)
        b=code.index('#pragma unroll',a+34)
        v=code[a:b].replace('raw','earlyV')
        code=code[:a]+code[b:]
        at=code.index('const uint4 u=raw[ii];',a)
        code=code[:at]+code[at:].replace('const uint4 u=raw[ii];','const uint4 u=earlyV[ii];',1)
        at=code.index('half *dst = &KV_smem[n][d0];',beg)
        code=code[:at]+v+'\n'+code[at:]
    Path(os.environ['B'],mode+'.cuh').write_text(code+'\n#define KERNEL grouped<3,false>\n')
