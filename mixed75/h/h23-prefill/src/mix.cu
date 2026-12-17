#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace {
constexpr int N=4608,K=2048,S=8;
union V {uint4 raw;half h[8]; __device__ V(){}};
template<int NT,int ROUND>
__global__ void assemble(const half *__restrict__ x8,const half *__restrict__ x4,
    const int *ids,const int *map4,const float *w,half *out){
  int row=blockIdx.x/(256/NT), p=threadIdx.x+(blockIdx.x%(256/NT))*NT;
  int off=row*8;
  V a[8],b;
  int which=0;
  float wt[8];
  #pragma unroll
  for(int i=0;i<8;i++){
    int e=ids[off+i];
    int m=map4[max(e,0)];
    bool four=e>=0 && m>=0;
    which|=(int(four)<<i);
    wt[i]=w[off+i];
    const half *src=four?x4:x8;
    a[i].raw=e>=0 ? reinterpret_cast<const uint4*>(src)[(off+i)*256+p] : make_uint4(0,0,0,0);
  }
  #pragma unroll
  for(int j=0;j<8;j++){
    float s=0.f,t=0.f;
    #pragma unroll
    for(int i=0;i<8;i++){
      float v=__half2float(a[i].h[j]);
      if((which>>i)&1)t+=v;
      else if constexpr(ROUND==0)s=__fmaf_rn(v,wt[i],s);
      else s+=__fmul_rn(v,wt[i]);
    }
    b.h[j]=__hadd(__float2half_rn(s),__float2half_rn(t));
  }
  reinterpret_cast<uint4*>(out)[row*256+p]=b.raw;
}
// Sorted valid routed row IDs are a set, padded positions repeat the sentinel.
__global__ void bitmap(int *rows,const int *expert,const int *nn){
  int b=blockIdx.x, n=*nn, t=threadIdx.x;
  if(64*b>=n||(b&&expert[b-1]==expert[b]))return;
  int j=b+1;
  while(j*64<n&&expert[j]==expert[b])++j;
  int start=b*64,end=j*64;
  __shared__ unsigned s[1152];
  __shared__ int sums[128];
  #pragma unroll
  for(int i=t;i<1152;i+=128)s[i]=0;
  __syncthreads();
  for(int i=start+t;i<end;i+=128){
    unsigned r=rows[i];
    if(r<N*8)atomicOr(s+(r>>5),1u<<(r&31));
  }
  __syncthreads();
  unsigned masks[9];int count=0;
  #pragma unroll
  for(int i=0;i<9;i++){
    masks[i]=s[t*9+i];count+=__popc(masks[i]);
  }
  int scan=count;
  #pragma unroll
  for(int d=1;d<32;d*=2){
    int prev=__shfl_up_sync(~0u,scan,d);
    if((t&31)>=d)scan+=prev;
  }
  if((t&31)==31)sums[t>>5]=scan;
  __syncthreads();
  int base=start+scan-count;
  #pragma unroll
  for(int i=0;i<3;i++)if(i<(t>>5))base+=sums[i];
  #pragma unroll
  for(int i=0;i<9;i++){
    unsigned mask=masks[i];
    while(mask){rows[base++]=(9*t+i)*32+__ffs(mask)-1;mask&=mask-1;}
  }
  int limit=start+sums[0]+sums[1]+sums[2]+sums[3];
  for(int i=limit+t;i<end;i+=128)rows[i]=N*8;
}
}
extern "C" int merge(const half*x8,const half*x4,const int*ids,const int*map4,const float*w,half*out,int opt,cudaStream_t stream){
  #define CALL(t,r) assemble<t,r><<<N*(256/t),t,0,stream>>>(x8,x4,ids,map4,w,out)
  switch(opt){
    case 0:CALL(256,0);break; case 1:CALL(128,0);break; case 2:CALL(256,1);break;
    default:return -1;
  }
  return cudaPeekAtLastError();
}
extern "C" int stable(int*rows,const int*exp,const int*n,int blocks,cudaStream_t stream){
  bitmap<<<blocks,128,0,stream>>>(rows,exp,n);
  return cudaPeekAtLastError();
}
