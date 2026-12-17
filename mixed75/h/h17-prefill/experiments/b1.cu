// SPDX-License-Identifier: MIT
// Full packed GDN chunk. Exact lane map and recurrence of pipeline14.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
struct Vec {float4 lo,hi;};
__device__ __forceinline__ Vec unpack(uint4 x){
  float2 a=__half22float2(*reinterpret_cast<half2*>(&x.x));
  float2 b=__half22float2(*reinterpret_cast<half2*>(&x.y));
  float2 c=__half22float2(*reinterpret_cast<half2*>(&x.z));
  float2 d=__half22float2(*reinterpret_cast<half2*>(&x.w));
  return {{a.x,a.y,b.x,b.y},{c.x,c.y,d.x,d.y}};
}
template<int W,int U>
__global__ void sweep(const half *q,const half *k,const half *v,const float *g,const float *b,
                      float *state,half *o,float *cp,const int64_t *starts,float scale){
  constexpr int C=W*2, T=16;
  const int h=blockIdx.x, tid=threadIdx.x, lane=tid%16;
  const int c=tid/16, first=blockIdx.y*C, col=first+c;
  const int off=(h*128+col)*128+lane;
  q+=(h/2)*128; k+=(h/2)*128;
  float s[8],key[8],carry=0;
  Vec init=unpack(reinterpret_cast<const uint4*>(k)[lane]);
  #pragma unroll
  for(int j=0;j<8;j++){
    s[j]=state[off+16*j];key[j]=reinterpret_cast<float*>(&init)[j];
    carry+=s[j]*key[j];
  }
  #pragma unroll
  for(int d=8;d;d/=2)carry+=__shfl_down_sync(~0u,carry,d,16);
  __shared__ float4 Q[T][2][16],K[T][2][16];
  __shared__ float V[T][C],G[T],B[T];
  for(int i=0;i<4608;i+=T){
    __syncthreads();
    #pragma unroll
    for(int u=tid;u<T*16;u+=W*32){
      int t=u/16;
      Vec a=unpack(reinterpret_cast<const uint4*>(q)[(i+t)*128+lane]);
      Vec z=unpack(reinterpret_cast<const uint4*>(k)[min(i+t+1,4607)*128+lane]);
      Q[t][0][lane]=a.lo; Q[t][1][lane]=a.hi;
      K[t][0][lane]=z.lo; K[t][1][lane]=z.hi;
    }
    V[tid/C][tid%C]=__half2float(v[((i+tid/C)*16+h)*128+first+tid%C]);
    if(tid<T){ G[tid]=__expf(g[(i+tid)*16+h]); B[tid]=b[(i+tid)*16+h]; }
    __syncthreads();
    #pragma unroll U
    for(int t=0;t<T;t++){
      Vec a={Q[t][0][lane],Q[t][1][lane]},z={K[t][0][lane],K[t][1][lane]};
      float gate=G[t],delta=(V[t][c]-gate*carry)*B[t];
      delta=__shfl_sync(~0u,delta,0,16);
      float y=0; carry=0;
      #pragma unroll
      for(int j=0;j<8;j++){
        s[j]=fmaf(key[j],delta,gate*s[j]);
        y+=s[j]*reinterpret_cast<float*>(&a)[j];
        key[j]=reinterpret_cast<float*>(&z)[j];
        carry+=s[j]*key[j];
      }
      #pragma unroll
      for(int d=8;d;d/=2){
        float r=__shfl_down_sync(~0u,y,d,16);
        float f=__shfl_down_sync(~0u,carry,d,16);
        y+=r; carry+=f;
      }
      if(!lane)o[((i+t)*16+h)*128+col]=__float2half(y*scale);
    }
    if(cp && (i+T==2304||i+T==4608)){
      float* ptr=cp+(*starts+i/2304)*262144+off;
      #pragma unroll
      for(int j=0;j<8;j++)ptr[16*j]=s[j];
    }
  }
  #pragma unroll
  for(int j=0;j<8;j++)state[off+16*j]=s[j];
}
extern "C" int run(const half *q,const half *k,const half *v,const float *g,const float *b,
                   float *state,half *o,float *cp,const int64_t *starts,float scale,cudaStream_t stream,int m){
#define LAUNCH(W,U) sweep<W,U><<<dim3(16,64/W),W*32,0,stream>>>(q,k,v,g,b,state,o,cp,starts,scale)
  switch(m){
    case 84:LAUNCH(8,4);break;
    case 44:LAUNCH(4,4);break;
    default:return -1;
  }
  return (int)cudaGetLastError();
}
