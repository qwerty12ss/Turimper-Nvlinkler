#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "wordops.cuh"
namespace hactive{

template<int Mode>
__device__ __forceinline__ uint4 load_weight(const unsigned* p) {
    uint4 a;
    if constexpr(Mode==2 || Mode==3 || Mode==5 || Mode==9){
        asm("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else if constexpr(Mode==4){
        asm("ld.global.L1::evict_first.L2::128B.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else if constexpr(Mode==8){
        asm("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    }else{
        a=*reinterpret_cast<const uint4*>(p);
    }
    return a;
}
template<int Mode>
__device__ __forceinline__ unsigned load_input(const unsigned* p){
    unsigned a;
    if constexpr(Mode==1 || Mode==3 || Mode==4 || Mode==5 || Mode==8 || Mode==9)
        asm("ld.global.L1::evict_last.u32 %0,[%1];":"=r"(a):"l"(p));
    else a=*p;
    return a;
}
template<int Mode>
__device__ __forceinline__ uint4 load_scales(const unsigned short *p){
    uint4 a;
    if constexpr(Mode==5)
        asm("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];":
             "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    else a=*reinterpret_cast<const uint4*>(p);
    return a;
}
__device__ __forceinline__ void weave(unsigned &a,unsigned &b,int lane){
    unsigned spill=(lane&1)?a:b;
    unsigned pulled=__shfl_xor_sync(0xffffffff,spill,1);
    a=(lane&1)?pulled:a;
    b=(lane&1)?b:pulled;
}
template<int Mode>
__device__ __forceinline__ void read8(const unsigned* base,int lane,uint4 &a,uint4 &b){
    // Adjacent lanes cooperate. The second load uses the other half of a 64B stripe.
    if constexpr(Mode==6 || Mode==7 || Mode==8 || Mode==9){
        auto p=base+((lane&~1)*8+(lane&1)*4);
        a=load_weight<Mode>(p);
        b=load_weight<Mode>(p+8);
        weave(a.x,b.x,lane);weave(a.y,b.y,lane);weave(a.z,b.z,lane);weave(a.w,b.w,lane);
    }else{
        auto p=base+lane*8;
        a=load_weight<Mode>(p);
        b=load_weight<Mode>(p+4);
    }
}
// Qwen4 TP=2 SM75 only. 8 tree positions x 128 output columns per CTA.
// Humming e4m3/Marlin e2m1 resident planes are used without another repack.
struct alignas(16) Task {int first,local4;unsigned lo,hi;};
__global__ void order64(const int *ids,const int *fmt,Task *tasks,int *n){
  int i=threadIdx.x, w=i/32, lane=i%32;
  __shared__ unsigned used[2][256], counts[8];
  used[0][i]=0;used[1][i]=0;
  __syncthreads();
  if(i<64){
   unsigned e=ids[i];
   if(e<256)atomicOr(&used[w][e],1u<<lane);
  }
  __syncthreads();
  unsigned lo=used[0][i],hi=used[1][i];
  unsigned active=__ballot_sync(0xffffffff,(lo|hi)!=0);
  if(!lane)counts[w]=__popc(active);
  __syncthreads();
  int idx=__popc(active&((1u<<lane)-1));
  #pragma unroll
  for(int j=0;j<8;++j)if(j<w)idx+=counts[j];
  if(i==255)*n=idx+int((lo|hi)!=0);
  if(lo|hi)tasks[idx]={lo?__ffs(lo)-1:31+__ffs(hi),fmt[i],lo,hi};
}
using U=unsigned;
using V=unsigned long long;
__device__ __forceinline__ U mulh(U a, U b){
 U c;asm("mul.rn.f16x2 %0,%1,%2;":"=r"(c):"r"(a),"r"(b));return c;
}
__device__ __forceinline__ U de8(U val, U s){
 // packed pair in byte 1,3. Group scaling is done after correcting the E4 bias.
 U raw=(val&0x80008000u)|((val&0x7f007f00u)>>1);
 return mulh(raw,s);
}
__device__ __forceinline__ U de4(U val, U s){
 U raw=(val&0x80008000u)|((val&0x70007000u)>>3);
 return mulh(raw,s);
}
__device__ __forceinline__ U twice(U v){return (v&65535u)*65537u;}
__device__ __forceinline__ void mma(float *c,U a,U b,U x){
 asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
   "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
   : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a),"r"(b),"r"(x));
}
template<bool FP4,int S,int Mode,int Act,int Config,int Unroll>
__device__ __forceinline__ void compute(const U * __restrict__ W,const unsigned short * __restrict__ scale,
 const U* __restrict__ X,float (&c)[4][4],int row,bool live){
 int t=threadIdx.x,lane=t&31,g=lane>>2,pair=lane&3,grp=t>>6;
 // One warp handles n64. Each lane owns 8 columns and 2 positions.
 uint4 bs;
 #pragma unroll Unroll
 for(int j=grp;j<128;j+=S){
   U x0=0,x1=0;
   if(Act!=2 || live){
     x0=load_input<Mode>(X+row*1024+j*8+pair);
     x1=load_input<Mode>(X+row*1024+j*8+pair+4);
   }
   if constexpr(FP4){
     uint4 q=load_weight<Mode>(W+j*1024+lane*4);
     U sc0=*reinterpret_cast<const U*>(scale+j*256+g*4);
     U sc1=*reinterpret_cast<const U*>(scale+j*256+g*4+2);
     U vals[4]={q.x,q.y,q.z,q.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U b=(i<2?sc0:sc1)>>(8*(i&1));
       U s0=wordops::nvscale<0,Config>(b),s1=wordops::nvscale<1,Config>(b);
       U z=vals[i];
       mma(c[i],de4(z<<12,s0),de4(z<<4,s1),x0);
       mma(c[i],de4(z<<8,s0),de4(z,s1),x1);
     }
   }else{
     uint4 a,b;read8<Mode>(W+j*2048,lane,a,b);
     if((j&7)==grp){
       bs=load_scales<Mode>(scale+(j>>3)*512+g*8);
       if constexpr(Config&16){
          bs.x=mulh(bs.x,0x5c005c00u);bs.y=mulh(bs.y,0x5c005c00u);
          bs.z=mulh(bs.z,0x5c005c00u);bs.w=mulh(bs.w,0x5c005c00u);
       }
     }
     U scales[4]={bs.x,bs.y,bs.z,bs.w};
     U vals[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U sc=(Config&16)?scales[i]:mulh(scales[i],0x5c005c00u);
       U s0=wordops::fp8scale<0,Config>(sc),s1=wordops::fp8scale<1,Config>(sc);
       U u=vals[2*i],v=vals[2*i+1];
       mma(c[i],mulh(wordops::raw<0,Config>(u),s0),mulh(wordops::raw<0,Config>(v),s1),x0);
       mma(c[i],mulh(wordops::raw<1,Config>(u),s0),mulh(wordops::raw<1,Config>(v),s1),x1);
     }
   }
 }
}

template<int Method>
__device__ __forceinline__ half exact_activation(half gate,half up,const half*table) {
 half v;
 if constexpr(Method==0){
   const float x=__half2float(gate);
   v=__float2half_rn(x/(1.f+expf(-x)));
 }else if constexpr(Method==1){
   v=table[__half_as_ushort(gate)];
 }else{
   unsigned short a;
   asm("ld.global.L1::evict_last.u16 %0,[%1];":"=h"(a):"l"(table+__half_as_ushort(gate)));
   v=__ushort_as_half(a);
 }
 const float u=__fadd_rn(__half2float(up),0.f);
 return __float2half_rn(__half2float(v)*u);
}
__device__ __forceinline__ float4 plus4(float4 a,float4 b){
 return make_float4(__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w));
}
template<int M>
__device__ __forceinline__ void finish(float g,float u,float alpha,int col,int row,half* act,half* raw,const half* table){
 const half gate=__float2half_rn(g*alpha);
 const half up=__float2half_rn(u*alpha);
 if(raw){
    raw[row*512+col]=gate;
    raw[row*512+col+256]=up;
 }

 const int dst=(col&~15)+((col>>1)&3)*4+((col>>3)&1)*2+(col&1);
 act[row*256+dst]=exact_activation<M>(gate,up,table);
}
struct Epi {
        int g;
        __device__ __forceinline__ Epi(int group):g(group){}
        __device__ __forceinline__ int segment(int i)const{return i;}
        __device__ __forceinline__ int group(int i)const{return g;}
};

// Address is in units of float2. 4 parts, 4 segments, 2 weight halves,
// 4 pairs of rows, 2 rows within a pair and 8 columns per segment.
template<int Form,int Swap>
__device__ __forceinline__ int address(int q,int side,int rp,int row,int g){
    if constexpr(Form<5){
        int i;
        if constexpr(Form==0)i=q*64+side*32+g*4+rp;
        if constexpr(Form==1)i=q*64+side*32+rp*8+g;
        if constexpr(Form==2)i=rp*64+side*32+q*8+g;
        if constexpr(Form==3)i=rp*64+q*16+side*8+g;
        if constexpr(Form==4)i=side*128+q*32+rp*8+g;
        return i*2+(row^(q&Swap));
    }
    if constexpr(Form==5)return rp*128+row*64+side*32+q*8+g;
    if constexpr(Form==6)return q*128+rp*32+row*16+side*8+g;
    if constexpr(Form==7)return side*256+rp*64+row*32+q*8+g;
}

template<int Form,int Reader,int Sparse,int Swap>
__global__ void active13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* act,half* raw,const half* table){
 constexpr int S=4,Mode=2,Act=1,Shared=0,Config=0,Unroll=4;
const int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63;
 int idx=blockIdx.x/4;
 if(idx>=*count)return;
 Task task=tasks[idx];
 int row=lane>>2;
 bool live=((row<4?task.lo:task.hi)>>(8*(row&3)))&255;
 if constexpr (Act==1)row=live?row:task.first>>3;
 int n64=(blockIdx.x%4)+4*((t>>5)&1);
 float c[4][4]={};
 int f=task.local4;
 bool four=f>=0;
 float alpha=1;
 if(four){
   alpha=glob[f];
   compute<true,S,Mode,Act,Config,Unroll>(W4+f*131072+n64*128,s4+f*32768+n64*32,X,c,row,live);
 }else{
   int e=mapped[task.first]+off;
   compute<false,S,Mode,Act,Config,Unroll>(W8+e*262144+n64*256,s8+e*8192+n64*64,X,c,row,live);
 }


 // A lane owns one pair of input rows, two channels in each of four segments.
 // The high and low halves of one flag word refer to these two input rows.
 const int rp=lane&3, wside=tid>>5;
 const U bits=((rp<2?task.lo:task.hi)>>(16*(rp&1)))&65535u;
 __shared__ __align__(16) float2 buf[4][512];
 Epi writer(lane>>2);
 #pragma unroll
 for(int q=0;q<4;q++){
    const int seg=(Shared&&!four)?writer.segment(q):q;
    const int gr=(Shared&&!four)?writer.group(q):(lane>>2);
    const float2 a=make_float2(c[q][0],c[q][2]),b=make_float2(c[q][1],c[q][3]);
    if constexpr(Form<5){
        if(!Sparse||bits){
            int index=address<Form,0>(seg,wside,rp,0,gr);
            float4 ab=(Swap&&(seg&1))?make_float4(b.x,b.y,a.x,a.y):make_float4(a.x,a.y,b.x,b.y);
            *reinterpret_cast<float4*>(&buf[part][index])=ab;
        }
    }else{
        if(!Sparse||(bits&255))buf[part][address<Form,0>(seg,wside,rp,0,gr)]=a;
        if(!Sparse||(bits>>8))buf[part][address<Form,0>(seg,wside,rp,1,gr)]=b;
    }
 }
 __syncthreads();
 // Reader 1 places all 32 result pairs of the same row in a single warp.
 const int seg=Reader?(lane>>3):part;
 const int gr=Reader?(lane&7):(lane>>2);
 const int pair=Reader?part:rp;
 const int side=wside;
 const int rowidx=2*pair+side;
 U sel=((rowidx<4?task.lo:task.hi)>>(8*(rowidx&3)))&255u;
 if(!sel)return;
 const int ig=address<Form,Swap>(seg,0,pair,side,gr);
 const int iu=address<Form,Swap>(seg,1,pair,side,gr);
 float4 sum;
 #pragma unroll
 for(int z=0;z<4;z++){
    float2 g=buf[z][ig],u=buf[z][iu];
    float4 v=make_float4(g.x,g.y,u.x,u.y);
    sum=z==0?v:plus4(sum,v);
 }
 Epi reader(gr);
 const int col=(!Shared&&!four)?reader.segment(seg)*16+reader.group(seg):seg*16+gr;
 const int base=64*(blockIdx.x%4)+col;
 do {
    const int r=rowidx*8+__ffs(sel)-1;
    finish<0>(sum.x,sum.z,alpha,base,r,act,raw,table);
    finish<0>(sum.y,sum.w,alpha,base+8,r,act,raw,table);
    sel&=sel-1;
 }while(sel);
}
extern "C" int active13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,f,r,s,w) case k:active13<f,r,s,w><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
  PICK(710000,0,0,0,0);
  PICK(710010,0,0,1,0);
  PICK(710100,0,1,0,0);
  PICK(710110,0,1,1,0);
  PICK(711000,1,0,0,0);
  PICK(711010,1,0,1,0);
  PICK(711100,1,1,0,0);
  PICK(711101,1,1,0,1);
  PICK(711110,1,1,1,0);
  PICK(711111,1,1,1,1);
  PICK(712000,2,0,0,0);
  PICK(712010,2,0,1,0);
  PICK(712100,2,1,0,0);
  PICK(712101,2,1,0,1);
  PICK(712110,2,1,1,0);
  PICK(712111,2,1,1,1);
  PICK(713000,3,0,0,0);
  PICK(713010,3,0,1,0);
  PICK(713100,3,1,0,0);
  PICK(713101,3,1,0,1);
  PICK(713110,3,1,1,0);
  PICK(713111,3,1,1,1);
  PICK(714000,4,0,0,0);
  PICK(714010,4,0,1,0);
  PICK(714100,4,1,0,0);
  PICK(714101,4,1,0,1);
  PICK(714110,4,1,1,0);
  PICK(714111,4,1,1,1);
  PICK(715000,5,0,0,0);
  PICK(715010,5,0,1,0);
  PICK(715100,5,1,0,0);
  PICK(715110,5,1,1,0);
  PICK(716000,6,0,0,0);
  PICK(716010,6,0,1,0);
  PICK(716100,6,1,0,0);
  PICK(716110,6,1,1,0);
  PICK(717000,7,0,0,0);
  PICK(717010,7,0,1,0);
  PICK(717100,7,1,0,0);
  PICK(717110,7,1,1,0);
 default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
}
extern "C" int active13_control(){return 110001;}
