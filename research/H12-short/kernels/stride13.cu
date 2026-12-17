
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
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
struct alignas(16) Task {int first,local4;unsigned lo,hi;};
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
// Same resident bytes, half or quarter as many columns per warp.
// X row still uses the original lane/4 of this warp. The weight projection
// and output address permute only independent columns of the MMA fragment.
template<int Bytes,int Mode>
__device__ __forceinline__ uint2 shard(const U* ptr){
  uint2 tmp;
  if constexpr(Bytes==8){
    if constexpr(Mode==0)tmp=*reinterpret_cast<const uint2*>(ptr);
    else if constexpr(Mode==8)
      asm("ld.global.L1::no_allocate.v2.u32 {%0,%1},[%2];":"=r"(tmp.x),"=r"(tmp.y):"l"(ptr));
    else
      asm("ld.global.L1::evict_first.v2.u32 {%0,%1},[%2];":"=r"(tmp.x),"=r"(tmp.y):"l"(ptr));
  }else{
    if constexpr(Mode==0)tmp.x=*ptr;
    else if constexpr(Mode==8)
      asm("ld.global.L1::no_allocate.u32 %0,[%1];":"=r"(tmp.x):"l"(ptr));
    else
      asm("ld.global.L1::evict_first.u32 %0,[%1];":"=r"(tmp.x):"l"(ptr));
    tmp.y=0;
  }
  return tmp;
}

template<int F,int Kind>
struct Tile{
    static constexpr int L=4/F;
    int prev_g,prev_lane,start,out;
    __device__ __forceinline__ Tile(int sub,int lane) {
        const int g=lane>>2;
        prev_g=sub*(8/F)+(Kind==0 ? g/F:g%(8/F));
        prev_lane=prev_g*4+(lane&3);
        start=L*(Kind==0?g%F:g/(8/F));
        out=prev_g+start*16;
    }
};

template<bool NV,bool Gate,int F,int Kind,int Unroll,int Mode>
__device__ __forceinline__ void project(const U* __restrict__ W,const unsigned short* __restrict__ scale,
 const U* __restrict__ X,int grp,const Tile<F,Kind>& tile,float (&c)[4/F][4]){
  constexpr int S=Gate?4:1;
  constexpr int L=4/F;
  constexpr int N=Gate?512:2048;
  constexpr int T=Gate?128:16;
  const int pair=threadIdx.x&3;
  const int g=tile.prev_g, lane=tile.prev_lane,start=tile.start;
  uint2 bs;
  #pragma unroll Unroll
  for(int j=grp;j<T;j+=S){
    U x0=load_input<Mode>(X+j*8+pair),x1=load_input<Mode>(X+j*8+pair+4);
    if constexpr(NV){
      uint2 q=shard<L*4,Mode>(W+j*(2*N)+lane*4+start);
      const U sc=*reinterpret_cast<const U*>(scale+j*(N/2)+g*4+(start&~1));
      #pragma unroll
      for(int i=0;i<L;++i){
        U b=sc>>(8*((start+i)&1));
        U s0=twice((b&255)<<7),s1=twice(((b>>16)&255)<<7);
        U z=(i==0?q.x:q.y);
        mma(c[i],de4(z<<12,s0),de4(z<<4,s1),x0);
        mma(c[i],de4(z<<8,s0),de4(z,s1),x1);
      }
    }else{
      const U *p=W+j*(4*N)+lane*8+start*2;
      uint4 a;
      if constexpr(L==2) a=load_weight<Mode>(p);
      else {
        const uint2 b=shard<8,Mode>(p);
        a=make_uint4(b.x,b.y,0,0);
      }
      if((j&7)==grp){
        const unsigned short *s=scale+(j>>3)*N+g*8+start*2;
        if constexpr(L==2){
          if constexpr(Mode==5)
            asm("ld.global.L1::evict_last.v2.u32 {%0,%1},[%2];":"=r"(bs.x),"=r"(bs.y):"l"(s));
          else bs=*reinterpret_cast<const uint2*>(s);
        }else{
          bs.x=load_input<Mode>(reinterpret_cast<const U*>(s));
          bs.y=0;
        }
      }
      #pragma unroll
      for(int i=0;i<L;++i){
        U sc=mulh(i==0?bs.x:bs.y,0x5c005c00u);
        U s0=twice(sc),s1=twice(sc>>16);
        U u=i==0?a.x:a.z,v=i==0?a.y:a.w;
        mma(c[i],de8(u<<8,s0),de8(v<<8,s1),x0);
        mma(c[i],de8(u,s0),de8(v,s1),x1);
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
template<int M>
__device__ __forceinline__ void finish(float g,float u,float alpha,int col,int row,half* act,half* raw,const half* table){
 const half gate=__float2half_rn(g*alpha);
 const half up=__float2half_rn(u*alpha);
 if(raw){
    raw[row*512+col]=gate;
    raw[row*512+col+256]=up;
 }
 act[row*256+col]=exact_activation<M>(gate,up,table);
}

template<int F,int Kind,int Unroll,int Mode,int Layout,int Sparse>
__global__ void __launch_bounds__(256,4) stride13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* act,half* raw,const half* table){
 constexpr int L=4/F;
 const int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63,side=tid>>5;
 const int idx=blockIdx.x/(4*F), stripe=(blockIdx.x/F)%4, sub=blockIdx.x%F;
 if(idx>=*count)return;
 const Task task=tasks[idx];
 int row=lane>>2;
 bool live=((row<4?task.lo:task.hi)>>(8*(row&3)))&255;
 row=live?row:task.first>>3;
 int n64=stripe+4*side;
 Tile<F,Kind> tile(sub,lane);
 float c[L][4]={};
 int f=task.local4;
 float alpha=1;
 if(f>=0){
   alpha=glob[f];
   project<true,true,F,Kind,Unroll,Mode>(W4+f*131072+n64*128,s4+f*32768+n64*32,X+row*1024,part,tile,c);
 }else{
   int e=mapped[task.first]+off;
   project<false,true,F,Kind,Unroll,Mode>(W8+e*262144+n64*256,s8+e*8192+n64*64,X+row*1024,part,tile,c);
 }
 const U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));
 __shared__ float4 buf[4][L][64];
 if(!Sparse||(bits&65535)){
   #pragma unroll
   for(int q=0;q<L;q++){
     if constexpr(Layout==0){
       buf[part][q][tid]=make_float4(c[q][0],c[q][1],c[q][2],c[q][3]);
     }else if constexpr(Layout==3){
       buf[part][q][tid]=make_float4(c[q][0],c[q][2],c[q][1],c[q][3]);
     }else{
       float* p=reinterpret_cast<float*>(buf[part][q]);
       #pragma unroll
       for(int j=0;j<4;j++){
         if constexpr(Layout==1)p[j*64+tid]=c[q][j];
         else p[j*64+lane*2+side]=c[q][j];
       }
     }
   }
 }
 __syncthreads();
 U sel=(bits>>(side*8))&255;
 if(!sel)return;
 if constexpr(Layout==3){
   if(part>=L)return;
   float2 x,y;
   #pragma unroll
   for(int k=0;k<4;k++){
     const float2 *p=reinterpret_cast<const float2*>(buf[k][part]);
     float2 a=p[2*lane+side],b=p[64+2*lane+side];
     if(k==0){x=a;y=b;}
     else{
       x.x=__fadd_rn(x.x,a.x);x.y=__fadd_rn(x.y,a.y);
       y.x=__fadd_rn(y.x,b.x);y.y=__fadd_rn(y.y,b.y);
     }
   }
   const int col=stripe*64+tile.out+part*16;
   while(sel){
      const int dst=((lane&3)*2+side)*8+__ffs(sel)-1;
      finish<0>(x.x,y.x,alpha,col,dst,act,raw,table);
      finish<0>(x.y,y.y,alpha,col+8,dst,act,raw,table);
      sel&=sel-1;
   }
 }else{
   const int q=part>>1;
   if(q>=L)return;
   const int h=part&1,j=h*2+side;
   float2 acc;
   #pragma unroll
   for(int k=0;k<4;k++){
     const float *p=reinterpret_cast<const float*>(buf[k][q]);
     float2 pair;
     if constexpr(Layout==0)pair=make_float2(p[4*lane+j],p[128+4*lane+j]);
     if constexpr(Layout==1)pair=make_float2(p[64*j+lane],p[64*j+lane+32]);
     if constexpr(Layout==2)pair=reinterpret_cast<const float2*>(p)[j*32+lane];
     if(!k)acc=pair;
     else{acc.x=__fadd_rn(acc.x,pair.x);acc.y=__fadd_rn(acc.y,pair.y);}
   }
   const int col=stripe*64+tile.out+q*16+h*8;
   while(sel){
      const int dst=((lane&3)*2+side)*8+__ffs(sel)-1;
      finish<0>(acc.x,acc.y,alpha,col,dst,act,raw,table);
      sel&=sel-1;
   }
 }
}
extern "C" int stride13_call(const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 half*act,half*raw,const half*table,int key,cudaStream_t stream){
#define PICK(k,f,t,u,m,l,s) case k:stride13<f,t,u,m,l,s><<<256*f,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,act,raw,table);break
 switch(key){
    PICK(220420,2,0,4,2,0,0);
    PICK(220424,2,0,4,2,0,1);
    PICK(220421,2,0,4,2,1,0);
    PICK(220425,2,0,4,2,1,1);
    PICK(220422,2,0,4,2,2,0);
    PICK(220426,2,0,4,2,2,1);
    PICK(220423,2,0,4,2,3,0);
    PICK(220427,2,0,4,2,3,1);
    PICK(221420,2,1,4,2,0,0);
    PICK(221424,2,1,4,2,0,1);
    PICK(221421,2,1,4,2,1,0);
    PICK(221425,2,1,4,2,1,1);
    PICK(221422,2,1,4,2,2,0);
    PICK(221426,2,1,4,2,2,1);
    PICK(221423,2,1,4,2,3,0);
    PICK(221427,2,1,4,2,3,1);
    PICK(220450,2,0,4,5,0,0);
    PICK(220454,2,0,4,5,0,1);
    PICK(220451,2,0,4,5,1,0);
    PICK(220455,2,0,4,5,1,1);
    PICK(220452,2,0,4,5,2,0);
    PICK(220456,2,0,4,5,2,1);
    PICK(220453,2,0,4,5,3,0);
    PICK(220457,2,0,4,5,3,1);
    PICK(220820,2,0,8,2,0,0);
    PICK(220824,2,0,8,2,0,1);
    PICK(220821,2,0,8,2,1,0);
    PICK(220825,2,0,8,2,1,1);
    PICK(220822,2,0,8,2,2,0);
    PICK(220826,2,0,8,2,2,1);
    PICK(220823,2,0,8,2,3,0);
    PICK(220827,2,0,8,2,3,1);
    PICK(240420,4,0,4,2,0,0);
    PICK(240424,4,0,4,2,0,1);
    PICK(240421,4,0,4,2,1,0);
    PICK(240425,4,0,4,2,1,1);
    PICK(240422,4,0,4,2,2,0);
    PICK(240426,4,0,4,2,2,1);
    PICK(240423,4,0,4,2,3,0);
    PICK(240427,4,0,4,2,3,1);
    default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
