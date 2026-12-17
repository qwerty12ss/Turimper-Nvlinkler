from pathlib import Path
import os
y=Path(os.environ['Y'])
for i,f in enumerate(['d0','d3','g3','g0','d5','g5']):
    code=(y/f'{f}.cu').read_text()
    code=code.replace('    __shared__ __align__(16) half Q_smem[QSA_BLOCK_M][QSA_STRIDE];','')
    code=code.replace('Q_smem[m][d0 + j]','KV_smem[m][d0 + j]')
    code=code.replace('    __shared__ __align__(16) half lut_smem[KV_FORMAT != 0 ? 256 : 1];','    half *lut_smem=nullptr;')
    a=code.index('    if constexpr (KV_FORMAT != 0)',code.index('// ---- Q load:'))
    b=code.index('    // ---- per-row',a)
    code=code[:a]+'''    __syncthreads();
    fragment<matrix_a,8,32,16,half,row_major> qs[4];
#pragma unroll
    for(int s=0;s<4;s++)load_matrix_sync(qs[s], &KV_smem[0][warp*64+s*16],QSA_STRIDE);
    __syncthreads();
'''+code[b:]
    code=code.replace('            load_matrix_sync(frag_a, &Q_smem[0][warp * 64 + step * 16], QSA_STRIDE);','')
    code=code.replace('mma_sync(frag_c, frag_a, frag_b_qk, frag_c);','mma_sync(frag_c, qs[step], frag_b_qk, frag_c);')
    (y/f'h{i}.cu').write_text(code)
