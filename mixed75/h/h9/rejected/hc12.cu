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
template<int K,int L,int MODE,bool FP32>
__device__ __forceinline__ void project(Frag<FP32>& frag,const F * __restrict__ x,const F * __restrict__ w,int tile,int start, uint4 *sm) {
  int l=threadIdx.x&31,g=l>>2,p=l&3;
  const U *xr=(const U*)(x+g*K+start)+p;
  const U *wr=(const U*)(w+(tile*16+g)*K+start)+p;
  if constexpr(MODE==0){
    #pragma unroll 16
    for(int i=0;i<L/2;i+=4) frag.step(wr[i],wr[i+4*K],xr[i]);
  }else if constexpr(MODE==1){
    const int begin=(tile*K+start)/8+(l>>4);
    #pragma unroll 4
    for(int i=0;i<L/32;i++){
      uint4 a=get12((const U*)w,begin+4*i,l), b=get12((const U*)w,begin+4*i+2,l);
      frag.step(a.x,b.x,xr[i*16]);frag.step(a.y,b.y,xr[i*16+4]);
      frag.step(a.z,b.z,xr[i*16+8]);frag.step(a.w,b.w,xr[i*16+12]);
    }
  }else{
    // One 128-element stripe per warp through swizzled shared memory.
    const uint4* wp=(const uint4*)(w+tile*16*K+start);
    #pragma unroll 2
    for(int i=0;i<L/128;i++){
      uint4 vals[8];
      #pragma unroll
      for(int j=0;j<8;j++)vals[j]=wp[(l/16+2*j)*(K/8)+i*16+(l&15)];
      __syncwarp();
      #pragma unroll
      for(int j=0;j<8;j++)sm[(32*j+l)^((l>>4)+2*j)]=vals[j];
      __syncwarp();
      #pragma unroll
      for(int j=0;j<16;j++){
        U a,b,addr=__cvta_generic_to_shared(sm+16*(l&15)+((l&15)^j));
        asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];":"=r"(a),"=r"(b):"r"(addr));
        frag.step(a,b,xr[64*i+j*4]);
      }
    }
  }
}
template<int MODE,bool FP32,int PARTS>
__global__ void down(const F *x,const F *w,F *parts,int n){
  int tile=blockIdx.x, s=blockIdx.y;
  __shared__ uint4 sm[MODE==2?256:1];
  Frag<FP32> f;
  project<8192,8192/PARTS,MODE>(f,x,w,tile,s*(8192/PARTS),sm);
  #pragma unroll
  for(int j=0;j<4;j++)parts[(s*8+2*(threadIdx.x&3)+(j&1))*n+tile*16+(threadIdx.x>>2)+8*(j/2)]=f.at(j);
}
template<int MODE,bool FP32,bool AUDIT>
__global__ void up(const F *__restrict__ x,const F *__restrict__ w,const F *__restrict__ xn,F *out,F *gate,float *prob) {
  int t=threadIdx.x,l=t&31,s=t>>5,h=blockIdx.x;
  __shared__ uint4 scratch[MODE==2?1024:1];
  __shared__ float gates[4][128];
  Frag<FP32> f;
  project<256,256,MODE>(f,x,w,128*s+h,0,scratch+(MODE==2?s*256:0));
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
template<bool FP32,bool AUDIT>
__global__ void up4(const F *__restrict__ x,const F *__restrict__ w,const F *__restrict__ xn,F *out,F *gate,float *prob){
  int l=threadIdx.x&31,g=l>>2,odd=g>>2,t=2*(l&3)+odd;
  int tile=blockIdx.x, c=tile*4+(g&3);
  Frag<FP32> f;
  project<256,256,1>(f,x,w,tile,0,nullptr);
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
extern "C" int runup(const F*x,const F*w,const F*xn,F*out,F*g,float*p,int v,cudaStream_t st){
#define UCASE(m,b) case 2*m+b: if(g)up<m,b,true><<<128,128,0,st>>>(x,w,xn,out,g,p);else up<m,b,false><<<128,128,0,st>>>(x,w,xn,out,g,p);break
#define WARPCASE(b) case 6+b: if(g)up4<b,true><<<512,32,0,st>>>(x,w,xn,out,g,p);else up4<b,false><<<512,32,0,st>>>(x,w,xn,out,g,p);break
 switch(v){UCASE(1,1);default:return -1;}
 return cudaGetLastError();
}
extern "C" int rundn(const F*x,const F*w,F*o,int n,int v,int parts,cudaStream_t st){
#define DCASE(m,b,s) case 2*m+b: down<m,b,s><<<dim3(n/16,s),32,0,st>>>(x,w,o,n);break
#define DSET(s) switch(v){DCASE(1,1,s);default:return -1;}
 if(parts==8){DSET(8)}else if(parts==4){DSET(4)}else if(parts==16){DSET(16)}else return -1;
 return cudaGetLastError();
}
template<int PARTS, bool RECORD>
__global__ void finish_down(const F *__restrict__ p, F *low, F *inj, F*raw, int n) {
  int r=blockIdx.x;
  int i=threadIdx.x;
  for(int c=i;c<n;c+=blockDim.x){
    float acc=0;
    #pragma unroll
    for(int q=0;q<PARTS;q++)acc=__fadd_rn(acc,__half2float(p[(q*8+r)*n+c]));
    F v=__float2half_rn(acc);
    if constexpr(RECORD)raw[r*n+c]=v;
    if(c<256){
      float a=__half2float(v)*.25f;
      low[r*256+c]=__float2half_rn(__fmul_rn(a,sigmoid_g(a)));
    }else if(c<260)inj[r*4+c-256]=v;
  }
}
extern "C" int finishdn(const F*p,F*low,F*inj,F*raw,int n,int s,cudaStream_t st) {
#define FINISH(m) if(raw)finish_down<m,true><<<8,256,0,st>>>(p,low,inj,raw,n);else finish_down<m,false><<<8,256,0,st>>>(p,low,inj,raw,n)
 if(s==8){FINISH(8);}else if(s==4){FINISH(4);}else if(s==16){FINISH(16);}else return -1;
 return cudaGetLastError();
}
__global__ void dc(const U*h,uint4*o){int i=blockIdx.x*256+threadIdx.x;o[i]=get12(h,i/16,i%16);}
extern "C" int debug12(const U* h,uint4*o,int n,cudaStream_t st){dc<<<n/2048,256,0,st>>>(h,o);return cudaGetLastError();}
