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
template<int W,int U,bool FP32>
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
  for(int d=8;d;d/=2)carry+=__shfl_xor_sync(~0u,carry,d,16);

  __shared__ float4 Q[FP32?T:1][2][16],K[FP32?T:1][2][16];
  __shared__ uint4 Qh[FP32?1:T][16],Kh[FP32?1:T][16];
  __shared__ float V[T][C],G[T],B[T];
  for(int i=0;i<4608;i+=8){
    __syncthreads();
    for(int p=i==0?0:i+8;p<=i+8 && p<4608;p+=8) {
      int start=p&8;
      for(int u0=tid;u0<128;u0+=32*W){
        int u=u0/16, t=start+u;
        uint4 aq=reinterpret_cast<const uint4*>(q)[(p+u)*128+lane];
        uint4 ak=reinterpret_cast<const uint4*>(k)[min(p+u+1,4607)*128+lane];
        if constexpr(FP32){
          Vec a=unpack(aq),z=unpack(ak);
          Q[t][0][lane]=a.lo; Q[t][1][lane]=a.hi;
          K[t][0][lane]=z.lo; K[t][1][lane]=z.hi;
        }else{Qh[t][lane]=aq;Kh[t][lane]=ak;}
      }
      if(tid<8*C)V[start+tid/C][tid%C]=__half2float(v[((p+tid/C)*16+h)*128+first+tid%C]);
      if(tid<8){ G[start+tid]=__expf(g[(p+tid)*16+h]); B[start+tid]=b[(p+tid)*16+h]; }
    }
    if(!i)__syncthreads();
    #pragma unroll U
    for(int x=0;x<8;x++){
      int t=(i&8)+x;
      Vec a,z;
      if constexpr(FP32){
        a={Q[t][0][lane],Q[t][1][lane]};z={K[t][0][lane],K[t][1][lane]};
      }else{a=unpack(Qh[t][lane]);z=unpack(Kh[t][lane]);}
      float gate=G[t],delta=(V[t][c]-gate*carry)*B[t];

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
        float f=__shfl_xor_sync(~0u,carry,d,16);
        y+=r; carry+=f;
      }
      if(!lane)o[((i+x)*16+h)*128+col]=__float2half(y*scale);
    }
    if(cp && (i+8==2304||i+8==4608)){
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
#define LAUNCH(W,U,F) sweep<W,U,F><<<dim3(16,64/W),W*32,0,stream>>>(q,k,v,g,b,state,o,cp,starts,scale)
  switch(m){
    case 22: LAUNCH(2,2,false); break;
    case 24: LAUNCH(2,4,false); break;
    case 28: LAUNCH(2,8,false); break;
    case 42: LAUNCH(4,2,false); break;
    case 44: LAUNCH(4,4,false); break;
    case 48: LAUNCH(4,8,false); break;
    case 82: LAUNCH(8,2,false); break;
    case 84: LAUNCH(8,4,false); break;
    case 88: LAUNCH(8,8,false); break;
    default:return -1;
  }
  return (int)cudaGetLastError();
}
