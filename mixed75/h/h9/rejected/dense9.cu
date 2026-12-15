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

// Header for each 4096 elements: offset in uint32, then the 32-bit exception mask.
// Within a 128-element tile, one group of 16 lanes reads three words per lane.
// 8 x fp16 per thread. Codes conserve the sign and 11 bits of the magnitude.
// Tiles with any other bit set are emitted as native uint4 per lane.
__device__ __forceinline__ U restore12(U v) {
    return ((v&0x07ff07ffu)<<3)|((v&0x08000800u)<<4);
}
__device__ __forceinline__ uint4 get12(const U* __restrict__ h,int t,int l) {
    const uint2 a=((const uint2*)h)[t>>5];
    const unsigned i=t&31;
    const U* p=h+a.x+48*i+16*__popc(a.y&((1u<<i)-1));
    if((a.y>>i)&1) return ((const uint4*)p)[l&15];
    unsigned x=p[l&15],y=p[16+(l&15)],z=p[32+(l&15)];
    unsigned b=((x&0xf000f000u)>>12)|((y&0xf000f000u)>>8)|((z&0xf000f000u)>>4);
    return make_uint4(restore12(x),restore12(y),restore12(z),restore12(b));
}

// Exact codes, including subnormals. A wide tile still stores all 16 bits.
// For the LM vocabulary, all magnitudes fit a separate 2048-entry lookup.
template<bool LM> __device__ __forceinline__ U decode_pair(U c,const unsigned short* lut){
    if constexpr(!LM)return restore12(c);
    unsigned a=lut[c&2047],b=lut[(c>>16)&2047];
    return (a|(b<<16))|((c&0x08000800u)<<4);
}
template<bool LM>
__device__ __forceinline__ uint4 item(const U* h,int t,int l,const unsigned short *lut){
    if constexpr(!LM)return get12(h,t,l);
    const U* p=h+t*48;
    U x=p[l&15],y=p[16+(l&15)],z=p[32+(l&15)];
    U b=((x&0xf000f000u)>>12)|((y&0xf000f000u)>>8)|((z&0xf000f000u)>>4);
    return make_uint4(decode_pair<LM>(x,lut),decode_pair<LM>(y,lut),decode_pair<LM>(z,lut),decode_pair<LM>(b,lut));
}
template<bool LM,bool FP32>
__global__ void dense9(const U *x,const U *w,const unsigned short* lut,F *y,int n) {
    // one warp per output tile, 8 token rows and 16 output channels
    int t=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x&31;
    if(t*16>=n)return;
    const U *xr=x+(l>>2)*1024+(l&3);
    int base=t*256+(l>>4);
    Frag<FP32> f;
    #pragma unroll 2
    for(int i=0;i<64;i++){
       uint4 a=item<LM>(w,base+4*i,l,lut),b=item<LM>(w,base+4*i+2,l,lut);
       f.step(a.x,b.x,xr[i*16]);f.step(a.y,b.y,xr[i*16+4]);
       f.step(a.z,b.z,xr[i*16+8]);f.step(a.w,b.w,xr[i*16+12]);
    }
    #pragma unroll
    for(int j=0;j<4;j++)y[(2*(l&3)+(j&1))*n+t*16+(l>>2)+8*(j/2)]=f.at(j);
}
__global__ void expand9(const U* h,const unsigned short* lut,uint4* out,bool lm){
    int i=blockIdx.x*256+threadIdx.x;
    out[i]=lm?item<true>(h,i>>4,i&15,lut):get12(h,i>>4,i&15);
}
extern "C" int expand(const U* h,const unsigned short* lut,uint4* out,int n,int lm,cudaStream_t st){
    expand9<<<n,256,0,st>>>(h,lut,out,lm);
    return cudaGetLastError();
}
extern "C" int launch9(const U*x,const U*w,const unsigned short*lut,F*y,int n,int flag,cudaStream_t st){
    #define V9(a,b) case 2*a+b:dense9<a,b><<<(n+63)/64,128,0,st>>>(x,w,lut,y,n);break;
    switch(flag){V9(0,0)V9(0,1)V9(1,0)V9(1,1)default:return -1;}
    return cudaGetLastError();
}
