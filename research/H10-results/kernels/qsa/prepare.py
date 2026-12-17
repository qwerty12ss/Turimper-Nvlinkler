"""Generate H10 from exact local H9 arithmetic. Never modify inputs."""
from pathlib import Path
import os
src=Path(os.environ['QSA_BASE'])
pre9=src/'mixed75/h/h9/src/pre9.cu'
header=pre9.read_text()
header=header[header.index('#include <cub'):header.index('__device__ __forceinline__ bool select_small_512')]
Path('selection.cuh').write_text(header)
s=(src/'prefill_sm75.cu').read_text()
s=s[:s.index('extern "C" int run_prefill')]
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('template<int SHARED,int ORDER>', 'template<int SHARED,int ORDER,int PHASE>')
replace('void prefill(', 'void filter_wmma(')
replace('int kb,int page){', '''int kb,int page,Meta* stats){
 // 0 = stratified sample. 1 = stream all scores and keep exact key pairs.
 // 2 = replay failed tiles in their own rows. 3 = arithmetic audit.
''')
replace('if(x>=vis[min(y+15,rows-1)])return;', '''if constexpr(PHASE==0){
   const int tiles=min(vis[y],stride)/64;
   // 64 evenly-spaced complete 64-key tiles from the shared visible prefix.
   if(tiles<64)return;
   x=((2*(int)blockIdx.x+1)*tiles/128)*64;
 } else {
   if constexpr(PHASE==2){if(!stats[y].retry)return;}
   if(x>=vis[min(y+15,rows-1)])return;
 }''')
replace('if(r<rows && col<vis[r])out[r*stride+col]=z;', '''if constexpr(PHASE==0){
     out[r*stride+blockIdx.x*64+kr+lane]=z;
   } else if constexpr(PHASE==1) {
     const bool valid=col<vis[r];
     const bool take=valid && z>=stats[r].threshold;
     const uint32_t mask=__ballot_sync(0xffffffffu,take);
     if(mask){
       unsigned at=0;
       if(lane==0)at=atomicAdd(&stats[r].count,__popc(mask));
       at=__shfl_sync(0xffffffffu,at,0);
       unsigned pos=at+__popc(mask&((1u<<lane)-1u));
       if(take && pos<CAP)
         reinterpret_cast<uint64_t*>(out+r*stride)[pos]=pack_score_block(nonneg_score_key(z),col);
     }
     if(__any_sync(0xffffffffu,valid && !isfinite(z)) && lane==0)
       atomicExch(&stats[r].bad,1u);
   } else if(col<vis[r])out[r*stride+col]=z;''')
Path('filter_wmma.cuh').write_text(s)
