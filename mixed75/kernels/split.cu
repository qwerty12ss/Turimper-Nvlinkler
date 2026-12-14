#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
// Gather unique routes separately for both formats. Keep a single legal,
// zero-weight dummy route in the original Humming path for masked rows.
template<class T> __global__ void partition(const int *ids,const T *weights,const int *map,int *ids8,T *weights8,int n,int *stats,int fallback) {
 __shared__ int used[256];
 int j=threadIdx.x;
 used[j]=0;__syncthreads();
 for(int i=j;i<n;i+=256){
   unsigned e=ids[i];if(e<256)atomicExch(used+e,1);
 }
 __syncthreads();
 bool selected=map[j]>=0;
 bool hit=used[j];
 if(hit)atomicAdd(stats+(int)selected,1);
 // Use an already requested FP8 expert when possible.
 __shared__ int first;
 if(!j) first=256;__syncthreads();
 if(hit&&!selected)atomicMin(&first,j);
 __syncthreads();
 if(!j&&first==256)atomicAdd(stats+2,1);
 int other=first==256?fallback:first;
 for(int i=j;i<n;i+=256){
   unsigned e=ids[i];
   bool mask=e>=256 || map[e]>=0;
   ids8[i]=mask?other:e;
   weights8[i]=mask?T(0.f):weights[i];
 }
}
extern "C" int split(int *a,float *b,int *c,int *d,float *e,int n,int *s,int backup,cudaStream_t stream){
 partition<<<1,256,0,stream>>>(a,b,c,d,e,n,s,backup);
 return cudaPeekAtLastError();
}
