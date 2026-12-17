"""Generate H11 #11 directly against the previous test implementation."""
from pathlib import Path
w=Path(__file__).resolve().parent
lab=w.parents[1]/'qwen4-35b-sm75-tp2-20261204/performance/tp2-H10-lab-1215/qsa'
def rep(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
(w/'selection.cuh').write_bytes((lab/'selection.cuh').read_bytes())
s=(lab/'filter_wmma.cuh').read_text()
s=rep(s,'int w=threadIdx.x/32,lane=threadIdx.x&31;','''int w=threadIdx.x/32,lane=threadIdx.x&31;
 const int* original=reinterpret_cast<const int*>(stats+rows);
 int active=rows;
 if constexpr(PHASE==4) {
    active=stats[0].retry;
    if(y>=active)return;
    q=reinterpret_cast<const half*>(original+rows);
 }''')
s=rep(s,'if(x>=vis[min(y+15,rows-1)])return;', '''if constexpr(PHASE==4){
      // No assumption on which failing row acquired the first slot.
      if(x>=vis[rows-1])return;
   } else if(x>=vis[min(y+15,rows-1)])return;''')
s=rep(s,'int r=y+qr/4+j;', '''int r=y+qr/4+j;
   if constexpr(PHASE==4){
      if(r>=active)continue;
      r=original[r];
   }''')
(w/'filter11.cuh').write_text(s)
s=(lab/'qsa10.cu').read_text().split('// Stage 7.')[0]
s=rep(s,'#include "filter_wmma.cuh"','#include "filter11.cuh"')
s=rep(s,"int stride,int* ids,Meta* stats){","int stride,int* ids,Meta* stats,const half* input,int rows){")
s=rep(s,'if(!t)atomicExch(&stats[r&~15].retry,1u);','''// Every failing row has exactly one CTA. All of its 512 elements
        // are copied once, rather than recalculated for each key tile.
        int* original=reinterpret_cast<int*>(stats+rows);
        half* compact=reinterpret_cast<half*>(original+rows);
        if(!t){ b.m[0]=atomicAdd(&stats[0].retry,1u); original[b.m[0]]=r; }
        __syncthreads();
        compact[b.m[0]*512+t]=input[r*512+t];''')
s=rep(s,'finish_accepted<<<rows,512,0,st>>>(buf,width,ids,stats);','finish_accepted<<<rows,512,0,st>>>(buf,width,ids,stats,q,rows);')
s=rep(s,'filter_wmma<1,2,2>','filter_wmma<1,2,4>')
s=rep(s,'int pre10(','int pre11(')
# Inactive entries of the final 16-row WMMA tile must be initialized,
# even though their scores are never read. Cost included in the benchmark.
s=rep(s,'}else if(mode==2){','''}else if(mode==2){
        int err=cudaMemsetAsync(reinterpret_cast<int*>(stats+rows)+rows,0,rows*1024,st);
        if(err)return err;''')
(w/'retry11.cu').write_text(s)
