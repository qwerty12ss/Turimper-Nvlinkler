// Reversible codes for the output head. Never approximate an absent value.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
using U=unsigned;
constexpr int D=3072;
__global__ void store_codes(const uint16_t* src,const int* inv,uint32_t* dst,int* errors){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    U a=0,b=0,c=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        int id=inv[src[8*i+k]];
        if(id<0||id>=4096){atomicAdd(errors,1);id=0;}
        if(k<4)a|=U(id&255)<<(8*k);
        else b|=U(id&255)<<(8*(k-4));
        c|=U(id>>8)<<(4*k);
    }
    int start=(i/32)*96+i%32;
    dst[start]=a;dst[start+32]=b;dst[start+64]=c;
}
extern "C" int store_codebook(int n,const uint16_t* src,const int* inv,U* dst,int* errors,cudaStream_t stream){
    store_codes<<<n*3,128,0,stream>>>(src,inv,dst,errors);
    return int(cudaGetLastError());
}
template<int W,bool packed>
__global__ void project(const half* w,const U* codes,const half* lut,const float* x,float* y,int n){
    int r=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    float sum[W]={};
    #pragma unroll 1
    for(int j=0;j<D;j+=256){
        int base=(r*D+j)/256*96+l;
        U a,b,c;uint4 raw;
        if(packed){a=codes[base];b=codes[base+32];c=codes[base+64];}
        else raw=*reinterpret_cast<const uint4*>(w+r*D+j+l*8);
        float4 vec[W][2];
        #pragma unroll
        for(int t=0;t<W;t++){
            vec[t][0]=*reinterpret_cast<const float4*>(x+t*D+j+l*8);
            vec[t][1]=*reinterpret_cast<const float4*>(x+t*D+j+l*8+4);
        }
        #pragma unroll
        for(int k=0;k<8;k++){
            float v;
            if(packed){
                int code=(((k<4?a:b)>>(8*(k%4)))&255)|(((c>>(4*k))&15)<<8);
                v=__half2float(__ldg(lut+code));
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
extern "C" int project_head(int n,int width,int packed,const half* w,const U* codes,const half* lut,const float* x,float* out,cudaStream_t stream){
#define RUN(wid,pack) project<wid,pack><<<n/4,128,0,stream>>>(w,codes,lut,x,out,n)
#define CASE(k) case k: if(packed){RUN(k,true);}else{RUN(k,false);}break
    switch(width){CASE(1);CASE(2);CASE(3);}
    return int(cudaGetLastError());
}
