// Single-sequence paged prefill indexer, FP16 inputs, FP32 scores.
// One 64-compressed-key by 16-query tile. Pages are multiples of 64.
// The two paths share output logic but differ in operand reuse.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
namespace m=nvcuda::wmma;
template<int ORDER>
__device__ __forceinline__ float sum_relu(float4 f) {
 float a=fmaxf(0.f,f.x), b=fmaxf(0.f,f.y), c=fmaxf(0.f,f.z), d=fmaxf(0.f,f.w);
 if(ORDER==0)return (a+b)+(c+d);
 if(ORDER==1)return (a+c)+(b+d);
 return ((a+b)+c)+d;
}
template<int SHARED,int ORDER,int PHASE>
__global__ void filter_wmma(const half* __restrict__ q,const half* __restrict__ k,
    const int* __restrict__ table,const int* __restrict__ vis,
    float* __restrict__ out,int rows,int stride,int kb,int page,Meta* stats){
 // 0 = stratified sample. 1 = stream all scores and keep exact key pairs.
 // 2 = replay failed tiles in their own rows. 3 = arithmetic audit.

 int x=blockIdx.x*64;
 int y=blockIdx.y*16;
 int w=threadIdx.x/32,lane=threadIdx.x&31;
 const int* original=reinterpret_cast<const int*>(stats+rows);
 int active=rows;
 if constexpr(PHASE==4) {
    active=stats[0].retry;
    if(y>=active)return;
    q=reinterpret_cast<const half*>(original+rows);
 }
 if constexpr(PHASE==0){
   const int tiles=min(vis[y],stride)/64;
   // 64 evenly-spaced complete 64-key tiles from the shared visible prefix.
   if(tiles<64)return;
   x=((2*(int)blockIdx.x+1)*tiles/128)*64;
 } else {
   #if OMIT14
   if constexpr(PHASE==1) {
     int tiles=min(vis[y],stride)>>6;
     int u=int(blockIdx.x);
     // Complement of floor(((2*i+1)*tiles)/128), with integer tie handling.
     if(tiles>=64) {
        const int keep=tiles-64;
        if(u>=stride/64-64)return;
        x=(u<keep ? ((2*u+1)*tiles-1)/(2*keep) : u+64)*64;
     }
   }
   #endif
   if constexpr(PHASE==2){if(!stats[y].retry)return;}
   if constexpr(PHASE==4){
      // No assumption on which failing row acquired the first slot.
      if(x>=vis[rows-1])return;
   } else if(x>=vis[min(y+15,rows-1)])return;
 }
 constexpr int LD=136;
 constexpr int SLOT=32*40;
 __shared__ __align__(32) half shm[(SHARED==2)?2*64*LD:4*2*SLOT];
 int physical=table[x/page];
 const half* a=k+(int64_t)physical*kb+(x%page)*128;
 const half* b=q+y*512;
 if constexpr(SHARED>=1) {
   #pragma unroll
   for(int i=threadIdx.x;i<64*16;i+=128){
      int r=i/16,c=(i%16)*8;
      *reinterpret_cast<uint4*>(shm+r*LD+c)=*reinterpret_cast<const uint4*>(a+128*r+c);
      if constexpr(SHARED>=2){
          uint4 row=make_uint4(0,0,0,0);
          if(y+r/4<rows)row=*reinterpret_cast<const uint4*>(b+r*128+c);
          *reinterpret_cast<uint4*>(shm+64*LD+r*LD+c)=row;
      }
   }
   __syncthreads();
 }
 int kr=(w%2)*32,qr=(w/2)*32;
 constexpr int la=SHARED?LD:128,lb=SHARED>=2?LD:128;
 const half* aa=SHARED?shm:a;
 const half* bb=SHARED>=2?shm+64*LD:b;
 m::fragment<m::accumulator,16,16,16,float> acc[2][2];
 #pragma unroll
 for(int i=0;i<2;i++){
   #pragma unroll
   for(int j=0;j<2;j++)m::fill_fragment(acc[i][j],0.f);
 }
 #pragma unroll
 for(int t=0;t<128;t+=16) {
   m::fragment<m::matrix_a,16,16,16,half,m::row_major> key[2];
   m::fragment<m::matrix_b,16,16,16,half,m::col_major> query[2];
   #pragma unroll
   for(int i=0;i<2;i++){
      m::load_matrix_sync(key[i],aa+(kr+i*16)*la+t,la);
      #if PACK14
      if constexpr(PHASE==1) {
         // Copy the exact compiler-defined WMMA fragment. No assumed lane layout.
         int frag=t/16*4+qr/16+i;
         auto src=reinterpret_cast<const uint4*>(out+(y+(frag>>1))*stride+4096);
         static_assert(sizeof(query[i].x)==2*sizeof(uint4));
         uint4 v[2]={src[(frag&1)*64+lane],src[(frag&1)*64+lane+32]};
         __builtin_memcpy(query[i].x,&v,sizeof(v));
      }else
      #endif
      m::load_matrix_sync(query[i],bb+(qr+i*16)*lb+t,lb);
   }
   #pragma unroll
   for(int i=0;i<2;i++){
      #pragma unroll
      for(int j=0;j<2;j++)m::mma_sync(acc[i][j],key[i],query[j],acc[i][j]);
   }
 }
 if constexpr(SHARED>=1)__syncthreads();
 float* dst=reinterpret_cast<float*>(shm)+w*SLOT;
 #pragma unroll
 for(int i=0;i<2;i++){
   #pragma unroll
   for(int j=0;j<2;j++)m::store_matrix_sync(dst+i*16*40+j*16,acc[i][j],40,m::mem_row_major);
 }
 __syncwarp();
 int col=x+kr+lane;
 #pragma unroll
 for(int j=0;j<8;j++){
   int r=y+qr/4+j;
   if constexpr(PHASE==4){
      if(r>=active)continue;
      r=original[r];
   }
   float z=sum_relu<ORDER>(*reinterpret_cast<float4*>(dst+lane*40+j*4));
   if constexpr(PHASE==0){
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
   } else if(col<vis[r])out[r*stride+col]=z;
 }
}

#if PACK14
__global__ void pack14(const half* q,float* out,int stride){
   int frag=int(blockIdx.x)*4+(threadIdx.x>>5);
   int y=(frag>>5)*16;
   int t=(frag&31)/4, off=frag&3;
   m::fragment<m::matrix_b,16,16,16,half,m::col_major> v;
   m::load_matrix_sync(v,q+y*512+off*16*128+t*16,128);
   static_assert(sizeof(v.x)==2*sizeof(uint4));
   uint4 x[2];
   __builtin_memcpy(&x,v.x,sizeof(x));
   auto dst=reinterpret_cast<uint4*>(out+(y+((frag&31)>>1))*stride+4096);
   dst[(frag&1)*64+(threadIdx.x&31)]=x[0];
   dst[(frag&1)*64+(threadIdx.x&31)+32]=x[1];
}
#endif
