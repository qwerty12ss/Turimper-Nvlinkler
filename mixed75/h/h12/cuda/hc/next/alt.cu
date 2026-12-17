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
    constexpr int unroll=((MODE&15)<4?1:((MODE&15)<8?2:((MODE&15)<12?4:8)));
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
        for(int j=0;j<4;j++){
            if constexpr(MODE&16){
                uint4 v=reinterpret_cast<const uint4*>(X)[(t*4+j)*32+lane];
                xword[4*j]=v.x;xword[4*j+1]=v.y;xword[4*j+2]=v.z;xword[4*j+3]=v.w;
            }else{
                #pragma unroll
                for(int m=0;m<4;m++)xword[4*j+m]=X[(g*K+start+t*128)/2+4*(4*j+m)+u];
            }
        }
        restore(p,a);restore(q,b);
        #pragma unroll
        for(int j=0;j<16;j++)frag.step(LATE?a[j]:scale(a[j],.125f),LATE?b[j]:scale(b[j],.125f),xword[j]);
    }
    if constexpr(LATE){
        #pragma unroll
        for(int j=0;j<4;j++)frag.c[j]=__fmul_rn(frag.c[j],.125f);
    }
}
template<int MODE,bool FP32,int PARTS,int ORDER,int W>
__global__ void down(const F *x,const F *w,F *parts,int n){
  int job=blockIdx.x*W+threadIdx.x/32;
  int chunks=n/16;
  int tile=job%chunks,s=job/chunks;
  if constexpr(ORDER==1){tile=job/8;s=job&7;}
  if constexpr(ORDER==2){s=(s+tile)&7;}
  if constexpr(ORDER==3){tile=job/8;s=(job+(tile&3)*2)&7;}
  __shared__ uint4 sm[false?256:1];
  Frag<FP32> f;
  project<8192,8192/PARTS,MODE>(f,x,w,tile,s*(8192/PARTS),sm);
  #pragma unroll
  for(int j=0;j<4;j++)parts[(s*8+2*(threadIdx.x&3)+(j&1))*n+tile*16+((threadIdx.x&31)>>2)+8*(j/2)]=f.at(j);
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

// Alternate single-warp tile: 4 adjacent features x 4 branches x 8 positions.
// Swap the odd row of branch 0/2 with the even row of branch 1/3.
template<bool FP32,bool AUDIT,int MODE,int W>
__global__ void up4(const F *__restrict__ x,const F *__restrict__ w,const F *__restrict__ xn,F *out,F *gate,float *prob){
  int l=threadIdx.x&31,g=l>>2,odd=g>>2,t=2*(l&3)+odd;
  int tile=blockIdx.x*W+threadIdx.x/32, c=tile*4+(g&3);
  Frag<FP32> f;
  project<256,256,MODE>(f,x,w,tile,0,nullptr);
  float sum=0;
  #pragma unroll
  for(int z=0;z<2;z++){
    F ga=f.at(2*z),gb=f.at(2*z+1);
    float a=sigmoid_g(__half2float(ga)), b=sigmoid_g(__half2float(gb));
    if constexpr(AUDIT){
      int k=(t-odd)*8192+(z*2+odd)*2048+c;
      gate[k]=ga;gate[k+8192]=gb;prob[k]=a;prob[k+8192]=b;
    }
    float other=__shfl_xor_sync(0xffffffff,odd?a:b,16);
    sum=__fmaf_rn(odd?other:a,__half2float(xn[t*8192+(2*z)*2048+c]),sum);
    sum=__fmaf_rn(odd?b:other,__half2float(xn[t*8192+(2*z+1)*2048+c]),sum);
  }
  out[t*2048+c]=__float2half_rn(sum*.25f);
}

namespace fin{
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
    *reinterpret_cast<Vec<V>*>(inj?j+row*4+col-256:l+((col/32)*32+row*4+(col/2)%4)*8+2*((col/8)%4)+col%2)=result;
}
template<int N>int invoke(int id,const F*p,F*l,F*j,cudaStream_t stream){
#define CASE(id,v,m,b) case id:finish<v,N,m,b><<<(8*(m&&N==272?260:N)/v+b-1)/b,b,0,stream>>>(p,l,j);break
#define GROUP(n,v) CASE(n,v,true,32);CASE(n+1,v,true,64);CASE(n+2,v,false,32);CASE(n+3,v,false,64)
 switch(id){GROUP(0,1);GROUP(4,2);GROUP(8,4);CASE(12,1,true,128);CASE(13,1,false,128);default:return -1;}
 return cudaPeekAtLastError();
}
extern "C" int finishx(const F*p,F*l,F*j,int n,int id,cudaStream_t st) {
    if(n==272&&j)return invoke<272>(id,p,l,j,st);
    else if(n==256)return invoke<256>(id,p,l,j,st);
    else return -2;
}

}

extern "C" int rundn(const F*x,const F*w,F*o,int n,int v,int parts,cudaStream_t st){
    if(parts!=8 || (n!=256 && n!=272))return -1;
    switch(v){
case 0: down<10,true,8,0,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 1: down<10,true,8,0,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 2: down<10,true,8,0,4><<<n/2/4,128,0,st>>>(x,w,o,n);break;
case 3: down<10,true,8,0,8><<<n/2/8,256,0,st>>>(x,w,o,n);break;
case 4: down<10,true,8,1,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 5: down<10,true,8,1,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 6: down<10,true,8,1,4><<<n/2/4,128,0,st>>>(x,w,o,n);break;
case 7: down<10,true,8,1,8><<<n/2/8,256,0,st>>>(x,w,o,n);break;
case 8: down<10,true,8,2,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 9: down<10,true,8,2,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 10: down<10,true,8,3,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 11: down<10,true,8,3,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 12: down<7,true,8,0,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 13: down<7,true,8,0,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 14: down<7,true,8,0,4><<<n/2/4,128,0,st>>>(x,w,o,n);break;
case 15: down<7,true,8,0,8><<<n/2/8,256,0,st>>>(x,w,o,n);break;
case 16: down<7,true,8,1,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 17: down<7,true,8,1,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 18: down<7,true,8,1,4><<<n/2/4,128,0,st>>>(x,w,o,n);break;
case 19: down<7,true,8,1,8><<<n/2/8,256,0,st>>>(x,w,o,n);break;
case 20: down<7,true,8,2,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 21: down<7,true,8,2,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 22: down<7,true,8,3,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 23: down<7,true,8,3,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 24: down<3,true,8,0,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 25: down<3,true,8,0,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 26: down<3,true,8,0,4><<<n/2/4,128,0,st>>>(x,w,o,n);break;
case 27: down<3,true,8,0,8><<<n/2/8,256,0,st>>>(x,w,o,n);break;
case 28: down<3,true,8,1,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 29: down<3,true,8,1,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 30: down<3,true,8,1,4><<<n/2/4,128,0,st>>>(x,w,o,n);break;
case 31: down<3,true,8,1,8><<<n/2/8,256,0,st>>>(x,w,o,n);break;
case 32: down<3,true,8,2,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 33: down<3,true,8,2,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;
case 34: down<3,true,8,3,1><<<n/2/1,32,0,st>>>(x,w,o,n);break;
case 35: down<3,true,8,3,2><<<n/2/2,64,0,st>>>(x,w,o,n);break;

    default:return -1;}
    return cudaGetLastError();
}
extern "C" int runup(const F*x,const F*w,const F*xn,F*out,F*g,float*p,int v,cudaStream_t st){
    switch(v){
case 0: if(g)up<7,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<7,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 1: if(g)up<23,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<23,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 2: if(g)up<6,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<6,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 3: if(g)up<22,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<22,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 4: if(g)up<3,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<3,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 5: if(g)up<19,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<19,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 6: if(g)up<2,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<2,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 7: if(g)up<18,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<18,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 8: if(g)up<5,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<5,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 9: if(g)up<21,true,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<21,true,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 10: if(g)up4<true,true,7,1><<<512,32,0,st>>>(x,w,xn,out,g,p);else up4<true,false,7,1><<<512,32,0,st>>>(x,w,xn,out,g,p);break;
case 11: if(g)up4<true,true,7,2><<<256,64,0,st>>>(x,w,xn,out,g,p);else up4<true,false,7,2><<<256,64,0,st>>>(x,w,xn,out,g,p);break;
case 12: if(g)up4<true,true,7,4><<<128,128,0,st>>>(x,w,xn,out,g,p);else up4<true,false,7,4><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 13: if(g)up4<true,true,7,8><<<64,256,0,st>>>(x,w,xn,out,g,p);else up4<true,false,7,8><<<64,256,0,st>>>(x,w,xn,out,g,p);break;
case 14: if(g)up4<true,true,23,1><<<512,32,0,st>>>(x,w,xn,out,g,p);else up4<true,false,23,1><<<512,32,0,st>>>(x,w,xn,out,g,p);break;
case 15: if(g)up4<true,true,23,2><<<256,64,0,st>>>(x,w,xn,out,g,p);else up4<true,false,23,2><<<256,64,0,st>>>(x,w,xn,out,g,p);break;
case 16: if(g)up4<true,true,23,4><<<128,128,0,st>>>(x,w,xn,out,g,p);else up4<true,false,23,4><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 17: if(g)up4<true,true,23,8><<<64,256,0,st>>>(x,w,xn,out,g,p);else up4<true,false,23,8><<<64,256,0,st>>>(x,w,xn,out,g,p);break;
case 18: if(g)up4<true,true,6,1><<<512,32,0,st>>>(x,w,xn,out,g,p);else up4<true,false,6,1><<<512,32,0,st>>>(x,w,xn,out,g,p);break;
case 19: if(g)up4<true,true,6,2><<<256,64,0,st>>>(x,w,xn,out,g,p);else up4<true,false,6,2><<<256,64,0,st>>>(x,w,xn,out,g,p);break;
case 20: if(g)up4<true,true,6,4><<<128,128,0,st>>>(x,w,xn,out,g,p);else up4<true,false,6,4><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 21: if(g)up4<true,true,6,8><<<64,256,0,st>>>(x,w,xn,out,g,p);else up4<true,false,6,8><<<64,256,0,st>>>(x,w,xn,out,g,p);break;
case 22: if(g)up4<true,true,22,1><<<512,32,0,st>>>(x,w,xn,out,g,p);else up4<true,false,22,1><<<512,32,0,st>>>(x,w,xn,out,g,p);break;
case 23: if(g)up4<true,true,22,2><<<256,64,0,st>>>(x,w,xn,out,g,p);else up4<true,false,22,2><<<256,64,0,st>>>(x,w,xn,out,g,p);break;
case 24: if(g)up4<true,true,22,4><<<128,128,0,st>>>(x,w,xn,out,g,p);else up4<true,false,22,4><<<128,128,0,st>>>(x,w,xn,out,g,p);break;
case 25: if(g)up4<true,true,22,8><<<64,256,0,st>>>(x,w,xn,out,g,p);else up4<true,false,22,8><<<64,256,0,st>>>(x,w,xn,out,g,p);break;

    default:return -1;}
    return cudaGetLastError();
}
