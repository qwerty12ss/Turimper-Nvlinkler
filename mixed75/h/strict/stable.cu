// FP32 pivot verification and deterministic selection for the SM75 QSA prefill path.
// Each CTA owns one row. The original top-k is a pivot hint, never a source of tie order.
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <stdint.h>
namespace {
constexpr int N=256, K=512;
using Sort=cub::BlockRadixSort<unsigned,N,2>;
using Reduce=cub::BlockReduce<unsigned,N>;
using Scan=cub::BlockScan<int,N>;
__device__ __forceinline__ unsigned key(float x){
 if(x==0.f)return 0x80000000u;
 unsigned u=__float_as_uint(x);
 return u ^ ((u>>31)?0xffffffffu:0x80000000u);
}
__global__ void fixed(const float *z,const int* vis,int* ids,int stride,int vs,int *stats){
 int r=blockIdx.x,t=threadIdx.x;
 z+=r*stride;ids+=r*K;
 int n=min(vis[r*vs],stride);
 if(n<=K){
  ids[t]=t<n?t:-1; ids[t+N]=t+N<n?t+N:-1;
  return;
 }
 __shared__ union Storage{
  typename Sort::TempStorage sort;
  typename Reduce::TempStorage reduce;
  typename Scan::TempStorage scan;
 } data;
 __shared__ unsigned pivot,items[K],total,ties,lo,hi,add;
 unsigned low=0xffffffffu;
 #pragma unroll
 for(int j=0;j<2;j++){
  int x=ids[t+j*N];
  low=min(low,(unsigned)x<(unsigned)n?key(z[x]):0u);
 }
 unsigned hint=Reduce(data.reduce).Reduce(low,cuda::minimum<>{});
 if(t==0){pivot=hint;add=0;total=0;ties=0;lo=0;hi=0xffffffffu;}
 __syncthreads();
 // Concurrent writes are sorted below. No arithmetic uses the order of writes.
 for(int pass=0;pass<2;pass++){
  unsigned equal=0;
  for(int x=t;x<n;x+=N){
   unsigned v=key(z[x]);
   if(v>pivot){unsigned p=atomicAdd(&total,1u);if(p<K)items[p]=x;}
   equal+=(v==pivot);
  }
  if(equal)atomicAdd(&ties,equal);
  __syncthreads();
  if(total<K && total+ties>=K)break;
  // A coarse native histogram can lose candidates. Exact integer bisection,
  // only on that rare row, finds the largest key with >= K entries above or equal.
  if(t==0 && stats)atomicAdd(stats,1);
  __syncthreads();
  for(int bit=0;bit<32;bit++){
   unsigned mid=lo+((hi-lo)>>1)+((hi-lo)&1), count=0;
   for(int x=t;x<n;x+=N)count+=key(z[x])>=mid;
   unsigned s=Reduce(data.reduce).Sum(count);
   __syncthreads();
   if(t==0){if(s>=K)lo=mid;else hi=mid-1;}
   __syncthreads();
  }
  if(t==0){pivot=lo;total=0;ties=0;}
  __syncthreads();
 }
 if(t==0 && stats){atomicAdd(stats+1,1);if(total+ties>K)atomicAdd(stats+2,1);}
 if(total+ties==K){
  // All ties fit. Collect the remaining rows without depending on the proposed IDs.
  for(int x=t;x<n;x+=N)if(key(z[x])==pivot){
   unsigned p=total+atomicAdd(&add,1u);if(p<K)items[p]=x;
  }
 }else{
  int base=total;
  for(int start=0;start<n && base<K;start+=N){
   int x=start+t,eq=x<n && key(z[x])==pivot, prefix, sum;
   Scan(data.scan).ExclusiveSum(eq,prefix,sum);
   if(eq && base+prefix<K)items[base+prefix]=x;
   base+=sum;
   __syncthreads();
  }
 }
 __syncthreads();
 unsigned q[2]={items[t],items[t+N]};
 Sort(data.sort).SortBlockedToStriped(q,0,20);
 ids[t]=q[0];ids[t+N]=q[1];
}
}
extern "C" int stable(const float*z,const int*v,int*o,int rows,int stride,int vs,int*stats,cudaStream_t stream){
 if(rows<=0 || stride<1 || stride>1048576 || vs<=0)return -1;
 fixed<<<rows,N,0,stream>>>(z,v,o,stride,vs,stats);
 return cudaGetLastError();
}
