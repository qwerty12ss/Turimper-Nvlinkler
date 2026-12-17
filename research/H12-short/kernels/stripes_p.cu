#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "wordops.cuh"
namespace w13{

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

template<int Layout>
struct Position{
    static constexpr int delta=Layout&1?1:4;
    int lower,bank;
    __device__ __forceinline__ Position(int g){
        bank=Layout&2?g>>2:g&1;
        lower=(Layout&2?g&3:g>>1)*(Layout&1?2:1);
    }
    __device__ __forceinline__ int group(int i)const{return lower+(i>>1)*delta;}
    __device__ __forceinline__ int segment(int i)const{return 2*bank+(i&1);}
};
template<int Mode>
__device__ __forceinline__ uint2 read_scale_pair(const unsigned short *p){
    if constexpr(Mode==5){
        uint2 v;
        asm("ld.global.L1::evict_last.v2.u32 {%0,%1},[%2];":"=r"(v.x),"=r"(v.y):"l"(p));
        return v;
    }else return *reinterpret_cast<const uint2*>(p);
}
template<bool FP4,int S,int Mode,int Act,int Config,int Unroll,int Layout>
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
     Position<Layout> p(g);
     const U *q=W+j*2048+(p.lower*4+pair)*8+p.bank*4;
     uint4 a=load_weight<Mode>(q);
     uint4 b=load_weight<Mode>(q+p.delta*32);
     if((j&7)==grp){
       const unsigned short *s=scale+(j>>3)*512+p.lower*8+p.bank*4;
       uint2 sa=read_scale_pair<Mode>(s);
       uint2 sb=read_scale_pair<Mode>(s+p.delta*8);
       bs=make_uint4(sa.x,sa.y,sb.x,sb.y);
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
template<int Layout,int Shared,int Mode,int Config,int Unroll>
__global__ void stripes13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* act,half* raw,const half* table){
 constexpr int S=4,Act=1,M=0,Lay=0,Filter=0;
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
   compute<true,S,Mode,Act,Config,Unroll,Layout>(W4+f*131072+n64*128,s4+f*32768+n64*32,X,c,row,live);
 }else{
   int e=mapped[task.first]+off;
   compute<false,S,Mode,Act,Config,Unroll,Layout>(W8+e*262144+n64*256,s8+e*8192+n64*64,X,c,row,live);
 }

 U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));

 __shared__ float4 buf[4][4][64];
 constexpr bool by_token=(Lay%2==0);
 const int side=tid>>5;
 Position<Layout> ep(lane>>2);
 const int column=(!four&&!Shared)?ep.segment(part)*16+ep.group(part):part*16+lane/4;
 const int base=64*(blockIdx.x%4)+column;
 #pragma unroll
 for(int q=0;q<4;q++){
   const float4 v=by_token ? make_float4(c[q][0],c[q][2],c[q][1],c[q][3])
                           : make_float4(c[q][0],c[q][1],c[q][2],c[q][3]);
   if constexpr(Lay==2||Lay==3){
      float2* dest=reinterpret_cast<float2*>(buf[part][q]);
      dest[2*lane+side]=make_float2(v.x,v.y);
      dest[64+2*lane+side]=make_float2(v.z,v.w);
   }else if constexpr(Shared){
      int whole=side*32+ep.group(q)*4+(lane&3);
      buf[part][four?q:ep.segment(q)][four?tid:whole]=v;
   }else buf[part][q][tid]=v;
 }
 __syncthreads();
 if constexpr(Lay==4){
   if(side)return;
   if(Filter&&!(bits&65535))return;
   float4 g=buf[0][part][lane],u=buf[0][part][lane+32];
   #pragma unroll
   for(int q=1;q<4;q++){
      g=plus4(g,buf[q][part][lane]);
      u=plus4(u,buf[q][part][lane+32]);
   }
   #pragma unroll
   for(int z=0;z<2;z++){
     U sel=(bits>>(z*8))&255;
     while(sel){
        int r=((lane&3)*2+z)*8+__ffs(sel)-1;
        finish<M>(z?g.z:g.x,z?u.z:u.x,alpha,base,r,act,raw,table);
        finish<M>(z?g.w:g.y,z?u.w:u.y,alpha,base+8,r,act,raw,table);
        sel&=sel-1;
     }
   }
 }else{
   if(Filter&&(by_token? !((bits>>(8*side))&255) : !(bits&65535)))return;
   float4 sum;
   #pragma unroll
   for(int q=0;q<4;q++){
      float4 src;
      if constexpr(Lay<2){
         float2* p=reinterpret_cast<float2*>(buf[q][part]);
         float2 g=p[2*lane+side],u=p[64+2*lane+side];
         src=make_float4(g.x,g.y,u.x,u.y);
      }else src=buf[q][part][tid];
      sum=q==0?src:plus4(sum,src);
   }
   if constexpr(by_token){
     U sel=(bits>>(8*side))&255;
     while(sel){
        int r=((lane&3)*2+side)*8+__ffs(sel)-1;
        finish<M>(sum.x,sum.z,alpha,base,r,act,raw,table);
        finish<M>(sum.y,sum.w,alpha,base+8,r,act,raw,table);
        sel&=sel-1;
     }
   }else{
     #pragma unroll
     for(int z=0;z<2;z++){
       U sel=(bits>>(8*z))&255;
       while(sel){
         int r=((lane&3)*2+z)*8+__ffs(sel)-1;
         finish<M>(z?sum.y:sum.x,z?sum.w:sum.z,alpha,base+8*side,r,act,raw,table);
         sel&=sel-1;
       }
     }
   }
 }
}


extern "C" int stripe13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,l,s,m,c,u) case k:stripes13<l,s,m,c,u><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
  PICK(550004,0,0,2,0,4);
  PICK(550132,0,0,2,13,2);
  PICK(550134,0,0,2,13,4);
  PICK(550138,0,0,2,13,8);
  PICK(550292,0,0,2,29,2);
  PICK(550294,0,0,2,29,4);
  PICK(550298,0,0,2,29,8);
  PICK(550504,0,0,5,0,4);
  PICK(550634,0,0,5,13,4);
  PICK(550794,0,0,5,29,4);
  PICK(551004,0,1,2,0,4);
  PICK(551134,0,1,2,13,4);
  PICK(551294,0,1,2,29,4);
  PICK(551504,0,1,5,0,4);
  PICK(551634,0,1,5,13,4);
  PICK(551794,0,1,5,29,4);
  PICK(560004,1,0,2,0,4);
  PICK(560134,1,0,2,13,4);
  PICK(560294,1,0,2,29,4);
  PICK(560504,1,0,5,0,4);
  PICK(560634,1,0,5,13,4);
  PICK(560794,1,0,5,29,4);
  PICK(561004,1,1,2,0,4);
  PICK(561134,1,1,2,13,4);
  PICK(561294,1,1,2,29,4);
  PICK(561504,1,1,5,0,4);
  PICK(561634,1,1,5,13,4);
  PICK(561794,1,1,5,29,4);
  PICK(570004,2,0,2,0,4);
  PICK(570132,2,0,2,13,2);
  PICK(570134,2,0,2,13,4);
  PICK(570138,2,0,2,13,8);
  PICK(570292,2,0,2,29,2);
  PICK(570294,2,0,2,29,4);
  PICK(570298,2,0,2,29,8);
  PICK(570504,2,0,5,0,4);
  PICK(570634,2,0,5,13,4);
  PICK(570794,2,0,5,29,4);
  PICK(571004,2,1,2,0,4);
  PICK(571134,2,1,2,13,4);
  PICK(571294,2,1,2,29,4);
  PICK(571504,2,1,5,0,4);
  PICK(571634,2,1,5,13,4);
  PICK(571794,2,1,5,29,4);
  PICK(580004,3,0,2,0,4);
  PICK(580134,3,0,2,13,4);
  PICK(580294,3,0,2,29,4);
  PICK(580504,3,0,5,0,4);
  PICK(580634,3,0,5,13,4);
  PICK(580794,3,0,5,29,4);
  PICK(581004,3,1,2,0,4);
  PICK(581134,3,1,2,13,4);
  PICK(581294,3,1,2,29,4);
  PICK(581504,3,1,5,0,4);
  PICK(581634,3,1,5,13,4);
  PICK(581794,3,1,5,29,4);
 default:return cudaErrorInvalidValue;}
#undef PICK
 return cudaPeekAtLastError();
}
}
