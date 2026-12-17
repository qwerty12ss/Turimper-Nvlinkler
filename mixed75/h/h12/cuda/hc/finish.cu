#include <cuda_fp16.h>
#include <cuda_runtime.h>
using F=half;
__device__ __forceinline__ float sigmoid_g(float x){
    float e,r;
    float t=__fmul_rn(x,__uint_as_float(0xbfb8aa3b));
    asm("ex2.approx.f32 %0,%1;":"=f"(e):"f"(t));
    e=__fadd_rn(1.f,e);
    asm("div.full.f32 %0,%1,%2;":"=f"(r):"f"(1.f),"f"(e));
    return r;
}
template<int V> struct alignas(2*V) Vec {F h[V];};
template<int V, int N, bool TAIL, int BL>
__global__ void finish(const F *__restrict__ p,F *__restrict__ l,F *__restrict__ j) {
    constexpr int WIDTH=256/V;
    int a=blockIdx.x*BL+threadIdx.x;
    const bool inj=TAIL?a>=WIDTH*8:a%((N+V-1)/V)>=WIDTH;
    const int row=TAIL?(inj?(a-8*WIDTH)/(4/V):a/WIDTH):a/(N/V);
    const int col=TAIL?(inj?256+(a%(4/V))*V:(a%WIDTH)*V):(a%(N/V))*V;
    if(row>=8||col>=260||col>=N)return;
    Vec<V> x[8],result;
    #pragma unroll
    for(int s=0;s<8;s++)x[s]=*reinterpret_cast<const Vec<V>*>(p+(s*8+row)*N+col);
    #pragma unroll
    for(int u=0;u<V;u++){
        float f=0.f;
        #pragma unroll
        for(int s=0;s<8;s++)f=__fadd_rn(f,__half2float(x[s].h[u]));
        F low=__float2half_rn(f);
        if(!inj){
            float e=__half2float(low)*.25f;
            low=__float2half_rn(__fmul_rn(e,sigmoid_g(e)));
        }
        result.h[u]=low;
    }
    *reinterpret_cast<Vec<V>*>(inj?j+row*4+col-256:l+row*256+col)=result;
}
template<int N>int invoke(int id,const F*p,F*l,F*j,cudaStream_t stream){
#define CASE(id,v,m,b) case id:finish<v,N,m,b><<<(8*(m&&N==272?260:N)/v+b-1)/b,b,0,stream>>>(p,l,j);break
#define GROUP(n,v) CASE(n,v,true,32);CASE(n+1,v,true,64);CASE(n+2,v,false,32);CASE(n+3,v,false,64)
 switch(id){GROUP(0,1);GROUP(4,2);GROUP(8,4);CASE(12,1,true,128);CASE(13,1,false,128);default:return -1;}
 return cudaPeekAtLastError();
}
extern "C" int finish12(const F*p,F*l,F*j,int n,int id,cudaStream_t st) {
    if(n==272&&j)return invoke<272>(id,p,l,j,st);
    else if(n==256)return invoke<256>(id,p,l,j,st);
    else return -2;
}
