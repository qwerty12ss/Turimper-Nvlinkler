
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

template<bool Gate,int F,int Kind,int WARP,int Unroll,int Mode>
__global__ void narrow(const Task* __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U* X,const U* W8,const unsigned short *s8,
 const U*W4,const unsigned short *s4,const float*g,const float*prob,half* y){
 constexpr int THREADS=32*WARP;
 constexpr int L=4/F,N=Gate?512:2048;
 constexpr int NT=(N/64)*F/WARP;
 int i=blockIdx.x/NT;
 if(i>=*count)return;
 const Task a=tasks[i];
 int t=threadIdx.x,part=t/THREADS,tid=t%THREADS,lane=t&31;
 int atom=blockIdx.x%NT*WARP+tid/32;
 int n64=atom/F;
 Tile<F,Kind> tile(atom%F,lane);
 int row=lane>>2;
 const U* inp;
 if constexpr(Gate)inp=X+row*1024;
 else {
   U mask=((row<4?a.lo:a.hi)>>(8*(row&3)))&255;
   int r=mask?row*8+__ffs(mask)-1:a.first;
   inp=X+r*128;
 }
 float c[L][4]={};
 int f=a.local4;
 float alpha=1.f;
 if(f>=0){
    if constexpr(Gate)alpha=g[f];
    project<true,Gate,F,Kind,Unroll,Mode>(W4+f*(Gate?131072:65536)+n64*128,
                s4+f*(Gate?32768:16384)+n64*32,inp,part,tile,c);
 }else{
    int e=mapped[a.first]+off;
    project<false,Gate,F,Kind,Unroll,Mode>(W8+e*(Gate?262144:131072)+n64*256,
                s8+e*(Gate?8192:4096)+n64*64,inp,part,tile,c);
 }
 if constexpr(Gate){
   __shared__ float4 buf[3][L][THREADS];
   if(part){
    #pragma unroll
    for(int j=0;j<L;j++)buf[part-1][j][tid]=make_float4(c[j][0],c[j][1],c[j][2],c[j][3]);
   }
   __syncthreads();
   if(part)return;
   #pragma unroll
   for(int u=0;u<3;u++){
    #pragma unroll
    for(int j=0;j<L;j++){
     float4 b=buf[u][j][tid];
     c[j][0]+=b.x;c[j][1]+=b.y;c[j][2]+=b.z;c[j][3]+=b.w;
    }
   }
 }
 U bits=((lane&3)<2?a.lo:a.hi)>>(16*(lane&1));
 #pragma unroll
 for(int z=0;z<2;z++){
   U sel=(bits>>(z*8))&255;
   while(sel){
     int dst=((lane&3)*2+z)*8+__ffs(sel)-1;
     int out=dst*N+n64*64+tile.out;
     if constexpr(!Gate)alpha=f>=0?g[f]*prob[dst]:1.f;
     #pragma unroll
     for(int j=0;j<L;j++){
       int p=out+j*16;
       y[p]=__float2half_rn(c[j][z]*alpha);
       y[p+8]=__float2half_rn(c[j][2+z]*alpha);
     }
     sel&=sel-1;
   }
 }
}
extern "C" int w13x(const Task *tasks,const int* count,const int* mapped,int off,const U*X,
 const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*g,
 half *y8,half *y4,int split,cudaStream_t stream){
 if(y8!=y4)return cudaErrorInvalidValue;
 switch(split){
   case 20142: narrow<true,2,0,1,4,2><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20182: narrow<true,2,0,1,8,2><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20242: narrow<true,2,0,2,4,2><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20282: narrow<true,2,0,2,8,2><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20240: narrow<true,2,0,2,4,0><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20248: narrow<true,2,0,2,4,8><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20442: narrow<true,2,0,4,4,2><<<256,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20482: narrow<true,2,0,4,8,2><<<256,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20440: narrow<true,2,0,4,4,0><<<256,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 20448: narrow<true,2,0,4,4,8><<<256,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 21142: narrow<true,2,1,1,4,2><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 21182: narrow<true,2,1,1,8,2><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 21242: narrow<true,2,1,2,4,2><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 21282: narrow<true,2,1,2,8,2><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 21442: narrow<true,2,1,4,4,2><<<256,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 21482: narrow<true,2,1,4,8,2><<<256,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40142: narrow<true,4,0,1,4,2><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40182: narrow<true,4,0,1,8,2><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40242: narrow<true,4,0,2,4,2><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40282: narrow<true,4,0,2,8,2><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40240: narrow<true,4,0,2,4,0><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40248: narrow<true,4,0,2,4,8><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40442: narrow<true,4,0,4,4,2><<<512,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40482: narrow<true,4,0,4,8,2><<<512,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40440: narrow<true,4,0,4,4,0><<<512,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 40448: narrow<true,4,0,4,4,8><<<512,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 41142: narrow<true,4,1,1,4,2><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 41182: narrow<true,4,1,1,8,2><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 41242: narrow<true,4,1,2,4,2><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 41282: narrow<true,4,1,2,8,2><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 41442: narrow<true,4,1,4,4,2><<<512,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   case 41482: narrow<true,4,1,4,8,2><<<512,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,nullptr,y8); break;
   default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
extern "C" int w2x(const Task* tasks,const int* count,const int* mapped,int off,const U* X,const U* W8,
 const unsigned short *s8,const U* W4,const unsigned short *s4,const float*g,const float*prob,
 half* y,int which,cudaStream_t stream){
 switch(which){
   case 20145: narrow<false,2,0,1,4,5><<<4096,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20185: narrow<false,2,0,1,8,5><<<4096,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20245: narrow<false,2,0,2,4,5><<<2048,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20285: narrow<false,2,0,2,8,5><<<2048,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20240: narrow<false,2,0,2,4,0><<<2048,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20248: narrow<false,2,0,2,4,8><<<2048,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20445: narrow<false,2,0,4,4,5><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20485: narrow<false,2,0,4,8,5><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20440: narrow<false,2,0,4,4,0><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20448: narrow<false,2,0,4,4,8><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20845: narrow<false,2,0,8,4,5><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 20885: narrow<false,2,0,8,8,5><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21145: narrow<false,2,1,1,4,5><<<4096,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21185: narrow<false,2,1,1,8,5><<<4096,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21245: narrow<false,2,1,2,4,5><<<2048,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21285: narrow<false,2,1,2,8,5><<<2048,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21445: narrow<false,2,1,4,4,5><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21485: narrow<false,2,1,4,8,5><<<1024,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21845: narrow<false,2,1,8,4,5><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 21885: narrow<false,2,1,8,8,5><<<512,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40145: narrow<false,4,0,1,4,5><<<8192,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40185: narrow<false,4,0,1,8,5><<<8192,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40245: narrow<false,4,0,2,4,5><<<4096,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40285: narrow<false,4,0,2,8,5><<<4096,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40240: narrow<false,4,0,2,4,0><<<4096,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40248: narrow<false,4,0,2,4,8><<<4096,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40445: narrow<false,4,0,4,4,5><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40485: narrow<false,4,0,4,8,5><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40440: narrow<false,4,0,4,4,0><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40448: narrow<false,4,0,4,4,8><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40845: narrow<false,4,0,8,4,5><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 40885: narrow<false,4,0,8,8,5><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41145: narrow<false,4,1,1,4,5><<<8192,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41185: narrow<false,4,1,1,8,5><<<8192,32,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41245: narrow<false,4,1,2,4,5><<<4096,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41285: narrow<false,4,1,2,8,5><<<4096,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41445: narrow<false,4,1,4,4,5><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41485: narrow<false,4,1,4,8,5><<<2048,128,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41845: narrow<false,4,1,8,4,5><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   case 41885: narrow<false,4,1,8,8,5><<<1024,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
   default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
