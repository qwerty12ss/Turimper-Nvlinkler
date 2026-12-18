#pragma once
#include "layout.cuh"
namespace compact75 {
template<int W,int K,bool activate,int lanes,int rows>
__global__ void gemv(const Word* __restrict__ w,const float* __restrict__ x,float* y,int stride){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/lanes*rows,l=threadIdx.x%lanes;
    float sum[rows][W]={};
    #pragma unroll 1
    for(int j=l*8;j<K;j+=lanes*8){
        Block codes[rows];
        #pragma unroll
        for(int r=0;r<rows;r++)codes[r].load(w,((row+r)*K+j)/8);
        float4 vec[W][2];
        #pragma unroll
        for(int t=0;t<W;t++){
            vec[t][0]=*reinterpret_cast<const float4*>(x+t*K+j);
            vec[t][1]=*reinterpret_cast<const float4*>(x+t*K+j+4);
        }
        #pragma unroll
        for(int k=0;k<8;k++){
            #pragma unroll
            for(int r=0;r<rows;r++){
                float value=__half2float(__ushort_as_half(codes[r].at(k)));
                #pragma unroll
                for(int t=0;t<W;t++)sum[r][t]=fmaf(value,reinterpret_cast<float*>(&vec[t])[k],sum[r][t]);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<rows;r++){
        #pragma unroll
        for(int t=0;t<W;t++){
            float v=sum[r][t];
            #pragma unroll
            for(int i=lanes/2;i;i/=2)v+=__shfl_xor_sync(~0u,v,i,lanes);
            if(!l)y[t*stride+row+r]=activate?act(v):v;
        }
    }
}
static int variant=0;
template<int W,int K,bool activate=false,int lanes=32>
static void run(int n,cudaStream_t s,const half* w,const float* x,float* y,int stride){
    const Word* data=reinterpret_cast<const Word*>(w);
    if constexpr(W<=3){
        if(variant==1 || (variant==2&&W==3)){
            gemv<W,K,activate,lanes,2><<<n/(256/lanes),128,0,s>>>(data,x,y,stride);
            return;
        }
    }
    gemv<W,K,activate,lanes,1><<<n/(128/lanes),128,0,s>>>(data,x,y,stride);
}
}
namespace compact75 {
static unsigned flags;
extern "C" int compact_flags(int value){flags=value;return 0;}
}
