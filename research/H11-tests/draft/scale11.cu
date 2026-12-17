// Bit-preserving FP32 TP maximum, FP32 division -> FP16 and FP16 multiplication.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
template<int Threads>
__global__ void shared_scale11(const half2* p,const float* s,const float* gathered,
                              half2* result,float* maxima){
 constexpr int Tiles=3072/(Threads*4);
 int row=blockIdx.x/Tiles;
 float a=gathered[row],b=gathered[row+8];
 float high=(isnan(a)||a>b)?a:b;
 if(threadIdx.x==0&&blockIdx.x%Tiles==0)maxima[row]=high;
 float scalar=__fdiv_rn(s[row],high);
 half ratio=__float2half_rn(scalar);
 half2 scale=__halves2half2(ratio,ratio);
 int i=blockIdx.x*(Threads*2)+threadIdx.x;
 #pragma unroll
 for(int k=0;k<2;k++)result[i+Threads*k]=__hmul2(p[i+Threads*k],scale);
}
extern "C" int fused11(const half2*p,const float*s,const float*g,half2*out,float*maxima,int nthreads,cudaStream_t q){
 if(nthreads==128)shared_scale11<128><<<48,128,0,q>>>(p,s,g,out,maxima);
 else if(nthreads==64)shared_scale11<64><<<96,64,0,q>>>(p,s,g,out,maxima);
 else if(nthreads==256)shared_scale11<256><<<24,256,0,q>>>(p,s,g,out,maxima);
 else return cudaErrorInvalidValue;
 return cudaGetLastError();
}

