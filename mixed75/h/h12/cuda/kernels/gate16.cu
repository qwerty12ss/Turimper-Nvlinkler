// Qwen4 8x2048 to 256 logits. Preserve all eight rounded partials.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U=unsigned;
using F=half;
__device__ __forceinline__ void add(float &a,float &b,float &c,float &d,U x,U y,U w){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
   "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
   : "+f"(a),"+f"(b),"+f"(c),"+f"(d):"r"(x),"r"(y),"r"(w));
}
template<bool Act,int Mode>
__device__ __forceinline__ U read_one(const U *p){
 if constexpr(!Mode)return *p;
 U val;
 if constexpr(Act)asm("ld.global.L1::evict_last.u32 %0,[%1];":"=r"(val):"l"(p));
 else asm("ld.global.L1::evict_first.u32 %0,[%1];":"=r"(val):"l"(p));
 return val;
}
__device__ __forceinline__ float f(U x,int i){
 return __half2float(__ushort_as_half((unsigned short)(x>>(i*16))));
}
__device__ __forceinline__ U pair(float a,float b){
 return U(__half_as_ushort(__float2half_rn(a)))|(U(__half_as_ushort(__float2half_rn(b)))<<16);
}
template<bool Flip,int Warps,int Depth,int Mode>
__global__ void gate16(const U* __restrict__ X,const U* __restrict__ W,F* Out,F* Partial){
 const int t=threadIdx.x,lane=t&31,s=(blockIdx.y*Warps)+(t>>5);
 const int r=lane&3,g=lane>>2;
 const int c=blockIdx.x*(Flip?8:16)+g;
 const int k0=s*128+r;
 float a=0,b=0,c0=0,d=0;
 #pragma unroll Depth
 for(int j=0;j<32;j++){
    const U x=read_one<true,Mode>(X+g*1024+k0+4*j);
    const U w=read_one<false,Mode>(W+c*1024+k0+4*j);
    if constexpr(Flip)add(a,b,c0,d,x,x,w);
    else {
       const U h=read_one<false,Mode>(W+(c+8)*1024+k0+4*j);
       add(a,b,c0,d,w,h,x);
    }
 }
 if constexpr(Warps==8){
    __shared__ U first[256],second[Flip?1:256];
    first[t]=pair(a,b);
    if constexpr(!Flip)second[t]=pair(c0,d);
    __syncthreads();
    if(t>=32)return;
    const U a0=first[lane];
    a=f(a0,0);b=f(a0,1);
    if constexpr(!Flip){
        const U b0=second[lane];
        c0=f(b0,0);d=f(b0,1);
    }
    #pragma unroll
    for(int j=1;j<8;j++){
       U z=first[j*32+lane];
       a=__fadd_rn(a,f(z,0));b=__fadd_rn(b,f(z,1));
       if constexpr(!Flip){
          z=second[j*32+lane];
          c0=__fadd_rn(c0,f(z,0));d=__fadd_rn(d,f(z,1));
       }
    }
 }else Out=Partial+s*2048;
 if constexpr(Flip){
    U* p=reinterpret_cast<U*>(Out+g*256+blockIdx.x*8);
    p[r]=pair(a,b);
 }else{
    F *p=Out+2*r*256+c;
    p[0]=__float2half_rn(a);p[256]=__float2half_rn(b);
    p[8]=__float2half_rn(c0);p[264]=__float2half_rn(d);
 }
}
__global__ void plus8(const F *in,F*out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 float z=__half2float(in[i]);
 #pragma unroll
 for(int j=1;j<8;j++)z=__fadd_rn(z,__half2float(in[j*2048+i]));
 out[i]=__float2half_rn(z);
}
extern "C" int gate16_call(const U*x,const U*w,F*out,F*p,int code,cudaStream_t stream){
 if(!x||!w||!out)return cudaErrorInvalidValue;
#define RUN(k,f,n,d,m) case k:{ if(n!=8&&!p)return cudaErrorInvalidValue;gate16<f,n,d,m><<<dim3(f?32:16,8/n),32*n,0,stream>>>(x,w,out,p); if(n!=8)plus8<<<16,128,0,stream>>>(p,out);break;}
 switch(code){
  RUN(601080,0,1,8,0)
  RUN(601081,0,1,8,1)
  RUN(601160,0,1,16,0)
  RUN(601161,0,1,16,1)
  RUN(601320,0,1,32,0)
  RUN(601321,0,1,32,1)
  RUN(602080,0,2,8,0)
  RUN(602081,0,2,8,1)
  RUN(602160,0,2,16,0)
  RUN(602161,0,2,16,1)
  RUN(602320,0,2,32,0)
  RUN(602321,0,2,32,1)
  RUN(604080,0,4,8,0)
  RUN(604081,0,4,8,1)
  RUN(604160,0,4,16,0)
  RUN(604161,0,4,16,1)
  RUN(604320,0,4,32,0)
  RUN(604321,0,4,32,1)
  RUN(608080,0,8,8,0)
  RUN(608081,0,8,8,1)
  RUN(608160,0,8,16,0)
  RUN(608161,0,8,16,1)
  RUN(608320,0,8,32,0)
  RUN(608321,0,8,32,1)
  RUN(611080,1,1,8,0)
  RUN(611081,1,1,8,1)
  RUN(611160,1,1,16,0)
  RUN(611161,1,1,16,1)
  RUN(611320,1,1,32,0)
  RUN(611321,1,1,32,1)
  RUN(612080,1,2,8,0)
  RUN(612081,1,2,8,1)
  RUN(612160,1,2,16,0)
  RUN(612161,1,2,16,1)
  RUN(612320,1,2,32,0)
  RUN(612321,1,2,32,1)
  RUN(614080,1,4,8,0)
  RUN(614081,1,4,8,1)
  RUN(614160,1,4,16,0)
  RUN(614161,1,4,16,1)
  RUN(614320,1,4,32,0)
  RUN(614321,1,4,32,1)
  RUN(618080,1,8,8,0)
  RUN(618081,1,8,8,1)
  RUN(618160,1,8,16,0)
  RUN(618161,1,8,16,1)
  RUN(618320,1,8,32,0)
  RUN(618321,1,8,32,1)
 default:return cudaErrorInvalidValue;
 }
#undef RUN
 return cudaPeekAtLastError();
}
