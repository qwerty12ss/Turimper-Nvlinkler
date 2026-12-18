// Repack the *existing* half values. Normal half values originating in
// BF16 have 3 zero mantissa bits. Subnormals are stored verbatim.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
using U=unsigned;
constexpr int D=3072;
__device__ __forceinline__ U restore(int code,U sign){
    return unsigned(max(code,8*code-7168))|(sign<<15);
}
__global__ void store(const uint16_t* src,U* dst,int* errors){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    U a=0,b=0,c=0,d=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        U z=src[8*i+k],h=z&32767,sign=z>>15;
        U code=h<1024?h:896+(h>>3);
        if(code>=4096||restore(code,sign)!=z)atomicAdd(errors,1);
        if(k<4)a|=U(code&255)<<(8*k);
        else b|=U(code&255)<<(8*(k-4));
        c|=(code>>8)<<(4*k);
        d|=sign<<k;
    }
    int start=(i/32)*104;
    dst[start+i%32]=a;dst[start+32+i%32]=b;dst[start+64+i%32]=c;
    reinterpret_cast<unsigned char*>(dst+start+96)[i%32]=d;
}
extern "C" int pack(int n,const uint16_t* src,U* dst,int* errors,cudaStream_t stream){
    store<<<n*3,128,0,stream>>>(src,dst,errors);
    return int(cudaGetLastError());
}
template<int W,int unroll>
__global__ void project(const half* w,const U* codes,const float* x,float* y,int n){
    int r=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    float sum[W]={};
    constexpr int loops=unroll>0?unroll:1;
    #pragma unroll loops
    for(int j=0;j<D;j+=256){
        int base=(r*D+j)/256*104;
        U a,b,c,d;uint4 raw;
        if constexpr(unroll>0){
            a=codes[base+l];b=codes[base+32+l];c=codes[base+64+l];
            d=reinterpret_cast<const unsigned char*>(codes+base+96)[l];
        }else raw=*reinterpret_cast<const uint4*>(w+r*D+j+l*8);
        float4 vec[W][2];
        #pragma unroll
        for(int t=0;t<W;t++){
            vec[t][0]=*reinterpret_cast<const float4*>(x+t*D+j+l*8);
            vec[t][1]=*reinterpret_cast<const float4*>(x+t*D+j+l*8+4);
        }
        #pragma unroll
        for(int k=0;k<8;k++){
            float v;
            if constexpr(unroll>0){
                int code=(((k<4?a:b)>>(8*(k%4)))&255)|(((c>>(4*k))&15)<<8);
                v=__half2float(__ushort_as_half(restore(code,(d>>k)&1)));
            }else v=__half2float(reinterpret_cast<half*>(&raw)[k]);
            #pragma unroll
            for(int t=0;t<W;t++)sum[t]=fmaf(v,reinterpret_cast<float*>(&vec[t])[k],sum[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<W;t++){
        float v=sum[t];
        for(int i=16;i;i/=2)v+=__shfl_xor_sync(~0u,v,i);
        if(!l)y[t*n+r]=v;
    }
}
extern "C" int project_head(int n,int width,int mode,const half* w,const U* codes,const float* x,float* out,cudaStream_t stream){
#define RUN(wid,pack) project<wid,pack><<<n/4,128,0,stream>>>(w,codes,x,out,n)
#define CASE(k) case k: if(mode==2){RUN(k,2);}else if(mode==1){RUN(k,1);}else{RUN(k,0);}break
    switch(width){CASE(1);CASE(2);CASE(3);}
    return int(cudaGetLastError());
}
