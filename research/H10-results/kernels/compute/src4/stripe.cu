#include <cuda_runtime.h>
struct alignas(16) Task {int first,local4;unsigned lo,hi;};
// One logical TP rank. Only used on the 8x8 fixed verification graph.
// The fallback is a prevalidated resident FP8 expert if no FP8 is active.
__global__ void join64(const int *ids,const int *fmt,int *logical,int *original,
                       Task *tasks,int *n,int *stats,int fallback){
  const int t=threadIdx.x, w=t>>5, lane=t&31;
  __shared__ unsigned used[2][256], counts[8], cnt8[8];
  __shared__ int first;
  used[0][t]=0;used[1][t]=0;if(!t)first=256;
  __syncthreads();
  unsigned e=256;
  if(t<64){
    e=ids[t];
    if(e<256)atomicOr(&used[w][e],1u<<lane);
    if(original)original[t]=(int)e;
  }
  __syncthreads();
  const unsigned lo=used[0][t],hi=used[1][t];
  const int f=fmt[t];
  const unsigned active=__ballot_sync(0xffffffff,(lo|hi)!=0);
  const unsigned fp8=__ballot_sync(0xffffffff,(lo|hi)!=0 && f<0);
  if(!lane){
    counts[w]=__popc(active);cnt8[w]=__popc(fp8);
    if(fp8){
      atomicMin(&first,w*32+__ffs(fp8)-1);
      atomicAdd(stats,__popc(fp8));
    }
    if(active!=fp8)atomicAdd(stats+1,__popc(active^fp8));
  }
  __syncthreads();
  if(t<64)logical[t]=(e>=256 || fmt[e]>=0)?(first==256?fallback:first):(int)e;
  if(!t && first==256)atomicAdd(stats+2,1);
  int n8=0,n4=0;
  unsigned prior=(1u<<lane)-1;
  int i8=__popc(fp8&prior),i4=__popc((active^fp8)&prior);
  #pragma unroll
  for(int j=0;j<8;j++){
    int c8=cnt8[j],c4=counts[j]-c8;
    n8+=c8;n4+=c4;
    if(j<w){i8+=c8;i4+=c4;}
  }
  if(t==255)*n=n8+n4;
  int idx=f<0?i8+min(i8/3,n4):i4+min((i4+1)*3,n8);
  if(lo|hi)tasks[idx]={lo?__ffs(lo)-1:31+__ffs(hi),f,lo,hi};
}
extern "C" int prepare_joint(const int *ids,const int *fmt,int *logical,int *original,
                            Task *tasks,int *n,int *stats,int fallback,cudaStream_t st){
 if((unsigned)fallback>=256)return cudaErrorInvalidValue;
 join64<<<1,256,0,st>>>(ids,fmt,logical,original,tasks,n,stats,fallback);
 return cudaPeekAtLastError();
}
