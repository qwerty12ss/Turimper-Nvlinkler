"""Generate microbenchmarks that schedule adjacent weight tiles across routes."""
from pathlib import Path
src=Path(__file__).with_name('share.cu')
header=src.parents[2]/'decode/permute.cuh'
kernel=header.read_text()
kernel='template <bool down'+kernel.split('template <bool down')[1]
kernel=kernel.replace(', bool permute>',', int S>').replace('panel_expert','striped_panel').replace('if constexpr (permute)', 'if constexpr (true)')
kernel=kernel.replace('int j = blockIdx.y;', '''int j = S<0 ? blockIdx.y : (blockIdx.x >> (S<0?0:S));
    int bx = S<0 ? blockIdx.x : blockIdx.y*(1<<(S<0?0:S)) + (blockIdx.x & ((1<<(S<0?0:S))-1));''')
kernel=kernel.replace('int row = (blockIdx.x * 4','int row = (bx * 4')
kernel+='''
template<int S> void both_tiles(int n,Bank b,Route *routes,float *tmp,float *out,Plan *p,cudaStream_t s){
    constexpr int group=1<<(S<0?0:S);
    auto grid=[=](int count){return S<0?dim3(count,n):dim3(n*group,count/group);};
    striped_panel<false,4,S><<<grid(H/16),128,0,s>>>(b,routes,nullptr,tmp,p,nullptr);
    striped_panel<true,2,S><<<grid(L/8),128,0,s>>>(b,routes,tmp,out,p,nullptr);
}
'''
s=src.read_text().replace('#include "dual_expert.cuh"\n#include "single.inc"',kernel)
s=s[:s.index('            for(int mode:')]+'''            for(int mode:{0,1,2,3,4,5,6,0}){
                measure(d,"striped",width,dup,mode,[&](){
                    switch(mode){
'''+''.join('case %d:both_tiles<%d>(cells,bank,routes,tmp,out,plan,s);break;\n'%(i,i-1)for i in range(7))+'''                    }
'''+s[s.index('                },out,base,16);'):]
src.with_name('interleave.cu').write_text(s)
