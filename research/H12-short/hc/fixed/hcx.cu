// Qwen4 HC. One warp computes the eight verification rows times 16 channels.
// All weights and boundary tensors retain the native FP16 representation.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U=unsigned;
using F=half;
__device__ __forceinline__ float sigmoid_g(float x){
    float e,r;
    float t=__fmul_rn(x,__uint_as_float(0xbfb8aa3b));
    asm("ex2.approx.f32 %0,%1;":"=f"(e):"f"(t));
    e=__fadd_rn(1.f,e);
    asm("div.full.f32 %0,%1,%2;":"=f"(r):"f"(1.f),"f"(e));
    return r;
}
template<bool FP32> struct Frag {
  float c[4]={}; U h[2]={};
  __device__ __forceinline__ void step(U a,U b,U x){
    if constexpr(FP32)
      asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a),"r"(b),"r"(x));
    else
      asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};":"+r"(h[0]),"+r"(h[1]):"r"(a),"r"(b),"r"(x));
  }
  __device__ __forceinline__ F at(int i){
    if constexpr(FP32)return __float2half_rn(c[i]);
    return __ushort_as_half(h[i/2]>>((i&1)*16));
  }
};
// H12 / reversible P13 storage for the SM75 DFlash2 BF16->FP16 draft and head.
// A packet contains 16 adjacent m16n8k8 HMMA fragments of one output channel.
// Three low padding bits in each BF16-derived FP16 store the last three fragments.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
using U=unsigned;
using H=__half;
#define D __device__ __forceinline__
constexpr U KEEP=0xfff8fff8, TRIPLE=0x00070007, SIGN=0x80008000;
union Pack2 { __half2 h; U u; };
D U scale(U a,float factor){
    Pack2 x;
    x.u=a;
    x.h=__hmul2(x.h,__float2half2_rn(factor));
    return x.u;
}
D void put_missing(U (&p)[13],U(&r)[16]) {
    #pragma unroll
    for(int i=0;i<13;i++)p[i]=r[i]&KEEP;
    #pragma unroll
    for(int i=0;i<3;i++){
        U z=r[13+i];
        #pragma unroll
        for(int j=0;j<4;j++)p[i*4+j]|=(z>>(3*j+3)) & TRIPLE;
        p[12]|=(z&SIGN)>>(15-i);
    }
}
template<int I> D U missing(const U (&p)[13]){
    if constexpr(I<13)return p[I]&KEEP;
    else {
        constexpr int k=I-13;
        U z=(p[12]<<(15-k))&SIGN;
        #pragma unroll
        for(int j=0;j<4;j++)z|=(p[4*k+j]&TRIPLE)<<(3*j+3);
        return z;
    }
}
D void restore(const U(&p)[13],U(&r)[16]){
    #pragma unroll
    for(int i=0;i<13;i++)r[i]=p[i]&KEEP;
    r[13]=missing<13>(p);r[14]=missing<14>(p);r[15]=missing<15>(p);
}
// Packed storage in [N/16,K/128,2,13*32]. A single row is independently replaceable.
D int at(int m,int k128,int k,int lane){return ((m*(k/128)+k128)*2)*13*32+lane;}
D int loc(int pi,int lane,int i) {
    return i==12? pi+384 : pi+3*lane+(i/4)*128+(i%4);
}
D uint4 readv(const U *p){
    uint4 a;
    asm("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    return a;
}
D U read_cg(const U *p){
    U a;
    asm("ld.global.cg.u32 %0,[%1];":"=r"(a):"l"(p));
    return a;
}

template<int K,int L,int MODE,bool FP32>
D void project(Frag<FP32>& frag,const F * __restrict__ x,const F * __restrict__ w,int tile,int start, uint4 *sm) {
    constexpr bool CG=(MODE&1), LATE=(MODE&2);
    constexpr int unroll=(MODE<4?1:(MODE<8?2:(MODE<12?4:8)));
    const U* X=(const U*)x;
    const U* W=(const U*)w;
    int lane=threadIdx.x&31,u=lane&3,g=lane>>2;
    static_assert(FP32);
    #pragma unroll unroll
    for(int t=0;t<L/128;t++){
        int wi=at(tile,t+start/128,K,lane);
        U p[13],q[13],a[16],b[16],xword[16];
        #pragma unroll
        for(int j=0;j<3;j++){
            const U *h=W+loc(wi,lane,j*4);
            uint4 lo=CG?readv(h):*reinterpret_cast<const uint4*>(h);
            uint4 hi=CG?readv(h+416):*reinterpret_cast<const uint4*>(h+416);
            p[4*j]=lo.x;p[4*j+1]=lo.y;p[4*j+2]=lo.z;p[4*j+3]=lo.w;
            q[4*j]=hi.x;q[4*j+1]=hi.y;q[4*j+2]=hi.z;q[4*j+3]=hi.w;
        }
        p[12]=CG?read_cg(W+wi+384):W[wi+384];
        q[12]=CG?read_cg(W+wi+384+416):W[wi+384+416];
        #pragma unroll
        for(int j=0;j<16;j++)xword[j]=X[(g*K+start+t*128)/2+4*j+u];
        restore(p,a);restore(q,b);
        #pragma unroll
        for(int j=0;j<16;j++)frag.step(LATE?a[j]:scale(a[j],.125f),LATE?b[j]:scale(b[j],.125f),xword[j]);
    }
    if constexpr(LATE){
        #pragma unroll
        for(int j=0;j<4;j++)frag.c[j]=__fmul_rn(frag.c[j],.125f);
    }
}
template<int MODE,bool FP32,int PARTS>
__global__ void down(const F *x,const F *w,F *parts,int n){
  int tile=blockIdx.x, s=blockIdx.y;
  __shared__ uint4 sm[false?256:1];
  Frag<FP32> f;
  project<8192,8192/PARTS,MODE>(f,x,w,tile,s*(8192/PARTS),sm);
  #pragma unroll
  for(int j=0;j<4;j++)parts[(s*8+2*(threadIdx.x&3)+(j&1))*n+tile*16+(threadIdx.x>>2)+8*(j/2)]=f.at(j);
}
template<int MODE,bool FP32,bool AUDIT>
__global__ void up(const F *__restrict__ x,const F *__restrict__ w,const F *__restrict__ xn,F *out,F *gate,float *prob) {
  int t=threadIdx.x,l=t&31,s=t>>5,h=blockIdx.x;
  __shared__ uint4 scratch[false?1024:1];
  __shared__ float gates[4][128];
  Frag<FP32> f;
  project<256,256,MODE>(f,x,w,128*s+h,0,scratch+(false?s*256:0));
  #pragma unroll
  for(int j=0;j<4;j++){
    int c=(l>>2)+8*(j/2),r=2*(l&3)+(j&1);
    F v=f.at(j);
    float a=sigmoid_g(__half2float(v));
    gates[s][r*16+c]=a;
    if constexpr(AUDIT){int i=r*8192+s*2048+h*16+c;gate[i]=v;prob[i]=a;}
  }
  __syncthreads();
  int r=t>>4,c=h*16+(t&15);
  float sum=0;
  #pragma unroll
  for(int j=0;j<4;j++)sum=__fmaf_rn(gates[j][t],__half2float(xn[r*8192+j*2048+c]),sum);
  out[r*2048+c]=__float2half_rn(sum*.25f);
}

extern "C" int runup(const F*x,const F*w,const F*xn,F*out,F*g,float*p,int v,cudaStream_t st){
#define UCASE(m) case m: if(g)up<m,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<m,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
    switch(v) {
UCASE(0)UCASE(1)UCASE(2)UCASE(3)UCASE(4)UCASE(5)UCASE(6)UCASE(7)
    default:return -1;}
    return cudaGetLastError();
}
extern "C" int rundn(const F*x,const F*w,F*o,int n,int v,int parts,cudaStream_t st){
    if(parts!=8 || (n!=256 && n!=272))return -1;
#define DCASE(m) case m: down<m,true,8><<<dim3(n/16,8),32,0,st>>>(x,w,o,n);break;
    switch(v){
DCASE(0)DCASE(1)DCASE(2)DCASE(3)DCASE(4)DCASE(5)DCASE(6)DCASE(7)DCASE(8)DCASE(9)DCASE(10)DCASE(11)DCASE(12)DCASE(13)DCASE(14)DCASE(15)
    default:return -1;}
    return cudaGetLastError();
}
