"""Fit cold second-projection transfers under the first expert projection."""
from pathlib import Path
import os
base=Path(os.environ.get('TURIMPER_STATE',Path.home()/'.local/state/nemo75'))/'sprint/next/decode'
p=base/'expert.cuh'
s=p.read_text()
a=s.index('template <int CTA> __global__ void stage')
b=s.index('__device__ __forceinline__ void unpack4')
piece=s[a:b].replace('template <int CTA> __global__ void stage(Bank bank, Plan *plan, U *scratch)', 'template <int CTA,int side> __device__ __forceinline__ void half_stage(Bank bank, const Plan *plan, U *scratch)')
piece=piece.replace('words / (CTA * 128)', 'words / (2 * CTA * 128)').replace('int i = threadIdx.x + blockIdx.x * 128;', 'int i = side * (words/2) + threadIdx.x + blockIdx.x * 128;')
piece+='''template<int CTA> __global__ void up_stage(Bank b,const Plan *p,U *scratch){
    half_stage<CTA,0>(b,p,scratch);
}
'''
s=s[:b]+piece+s[b:]
s=s.replace('    stage<16><<<16, 128, 0, s>>>(b, a, scratch);','''    if (panel_mode == 4) {
        up_stage<16><<<16,128,0,s>>>(b,a,scratch);
        panel_expert<false,4,true,true,true>
            <<<dim3(T*width,1+H/16),128,0,s>>>(b,in,nullptr,tmp,a,scratch);
        panel_expert<true,2,true,true>
            <<<dim3(T*width,L/8),128,0,s>>>(b,in,tmp,partial,a,scratch);
        return;
    }
    stage<16><<<16, 128, 0, s>>>(b, a, scratch);''',1)
p.write_text(s)
p=base/'permute.cuh'
s=p.read_text().replace('bool interleave = false>', 'bool interleave = false, bool overlap=false>')
s=s.replace('    const Route *rt = routes + j / T;', '''    if constexpr(overlap) {
        // Launch a single wave of UVA copy CTAs before compute CTAs.
        // TP uses at least two rows, so there are at least 20 x blocks.
        static_assert(interleave && !down);
        if (!tile) {
            if (j<16)half_stage<16,1>(bank,plan,const_cast<U*>(scratch));
            return;
        }
        --tile;
    }
    const Route *rt = routes + j / T;''')
assert 'half_stage' in s
p.write_text(s)
p=base/'window.cuh'
p.write_text(p.read_text().replace('mode < 0 || mode > 3','mode < 0 || mode > 4'))
