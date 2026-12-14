#include <cuda_runtime.h>
// SM75, 64 routes. Two 32-bit masks per expert encode route order.
// For repeated warmup ids include as many 8-wide blocks as necessary.
__global__ void route_mask(const int* ids,const int* mapped,int* sorted,int* experts,int* count,int off){
  __shared__ unsigned used[2][256], offsets[8];
  int i=threadIdx.x, w=i>>5, lane=i&31;
  used[0][i]=0;used[1][i]=0;
  sorted[i]=sorted[i+256]=64;
  if(i<64)experts[i]=-1;
  __syncthreads();
  if(i<64)atomicOr(&used[w][max(0,min(255,ids[i]))],1u<<lane);
  __syncthreads();
  unsigned lo=used[0][i],hi=used[1][i];
  int n=__popc(lo)+__popc(hi);
  int blocks=(n+7)>>3;
  int prefix=blocks;
  #pragma unroll
  for(int j=1;j<=16;j*=2){
    int prev=__shfl_up_sync(~0u,prefix,j);
    if(lane>=j)prefix+=prev;
  }
  if(lane==31)offsets[w]=prefix;
  __syncthreads();
  int base=prefix-blocks;
  #pragma unroll
  for(int j=0;j<8;++j)if(w>j)base+=offsets[j];
  if(i==255)*count=8*(base+blocks);
  int k=0;
  while(lo|hi){
    int r=lo?__ffs(lo)-1:31+__ffs(hi);
    if(lo)lo&=lo-1;else hi&=hi-1;
    if(!(k&7))experts[base+k/8]=mapped[r]+off;
    sorted[8*base+k++]=r;
  }
}
extern "C" int route64(const int*a,const int*b,int*c,int*d,int*e,int off,cudaStream_t s){
 route_mask<<<1,256,0,s>>>(a,b,c,d,e,off);
 return cudaPeekAtLastError();
}
