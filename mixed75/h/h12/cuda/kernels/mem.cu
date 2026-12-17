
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
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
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
template<bool FP4,int S,int Mode>
__device__ __forceinline__ void compute(const U * __restrict__ W,const unsigned short * __restrict__ scale,
 const U* __restrict__ X,float (&c)[4][4]){
 int t=threadIdx.x,lane=t&31,g=lane>>2,pair=lane&3,grp=t>>6;
 // One warp handles n64. Each lane owns 8 columns and 2 positions.
 uint4 bs;
 #pragma unroll 4
 for(int j=grp;j<128;j+=S){
   U x0=load_input<Mode>(X+g*1024+j*8+pair),x1=load_input<Mode>(X+g*1024+j*8+pair+4);
   if constexpr(FP4){
     uint4 q=load_weight<Mode>(W+j*1024+lane*4);
     U sc0=*reinterpret_cast<const U*>(scale+j*256+g*4);
     U sc1=*reinterpret_cast<const U*>(scale+j*256+g*4+2);
     U vals[4]={q.x,q.y,q.z,q.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U b=(i<2?sc0:sc1)>>(8*(i&1));
       U s0=twice((b&255)<<7),s1=twice(((b>>16)&255)<<7);
       U z=vals[i];
       mma(c[i],de4(z<<12,s0),de4(z<<4,s1),x0);
       mma(c[i],de4(z<<8,s0),de4(z,s1),x1);
     }
   }else{
     uint4 a,b;read8<Mode>(W+j*2048,lane,a,b);
     if((j&7)==grp)bs=load_scales<Mode>(scale+(j>>3)*512+g*8);
     U scales[4]={bs.x,bs.y,bs.z,bs.w};
     U vals[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U sc=mulh(scales[i],0x5c005c00u);
       U s0=twice(sc),s1=twice(sc>>16);
       U u=vals[2*i],v=vals[2*i+1];
       mma(c[i],de8(u<<8,s0),de8(v<<8,s1),x0);
       mma(c[i],de8(u,s0),de8(v,s1),x1);
     }
   }
 }
}
template<int S,int Mode>
__global__ void mix13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* y8,half* y4){
 const int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63;
 int idx=blockIdx.x/4;
 if(idx>=*count)return;
 Task task=tasks[idx];
 int n64=2*(blockIdx.x%4)+((t>>5)&1);
 float c[4][4]={};
 int f=task.local4;
 bool four=f>=0;
 float alpha=1;
 if(four){
   alpha=glob[f];
   compute<true,S,Mode>(W4+f*131072+n64*128,s4+f*32768+n64*32,X,c);
 }else{
   int e=mapped[task.first]+off;
   compute<false,S,Mode>(W8+e*262144+n64*256,s8+e*8192+n64*64,X,c);
 }
 if constexpr(S>1){
   __shared__ float4 buf[S-1][4][64];
   if(part){
    #pragma unroll
    for(int i=0;i<4;i++)buf[part-1][i][tid]=make_float4(c[i][0],c[i][1],c[i][2],c[i][3]);
   }
   __syncthreads();
   if(part)return;
   #pragma unroll
   for(int j=0;j<S-1;j++){
    #pragma unroll
    for(int i=0;i<4;i++){
     float4 b=buf[j][i][tid];
     c[i][0]+=b.x;c[i][1]+=b.y;c[i][2]+=b.z;c[i][3]+=b.w;
    }
   }
 }
 // Row is original (tree position * 8 + top-k column), never a sorted ID.
 U bits=((lane&3)<2?task.lo:task.hi)>>(16*(lane&1));
 #pragma unroll
 for(int z=0;z<2;z++){
   U mask=(bits>>(z*8))&255;
   while(mask){
     int r=((lane&3)*2+z)*8+__ffs(mask)-1;
     int out=r*512+n64*64+lane/4;
     #pragma unroll
     for(int i=0;i<4;i++){
       int a=out+i*16;
       half p=__float2half_rn(c[i][z]*alpha),q=__float2half_rn(c[i][2+z]*alpha);
       // W2 consumes a single plane in the original top-k order.
       y8[a]=p;y8[a+8]=q;
     }
     mask&=mask-1;
   }
 }
}
// A row is a top-8 slot, not the token number. A token cannot select an expert twice.
template<bool NV,int S,int Mode>
__device__ __forceinline__ void down(const U* __restrict__ W,const unsigned short* __restrict__ scale,
 const U* __restrict__ X,int grp,float (&c)[4][4]){
 int lane=threadIdx.x&31,g=lane>>2,pair=lane&3;
 uint4 bs;
 #pragma unroll 4
 for(int j=grp;j<16;j+=S){
   U x0=load_input<Mode>(X+j*8+pair),x1=load_input<Mode>(X+j*8+pair+4);
   if constexpr(NV){
     uint4 q=load_weight<Mode>(W+j*4096+lane*4);
     U sc0=*reinterpret_cast<const U*>(scale+j*1024+g*4);
     U sc1=*reinterpret_cast<const U*>(scale+j*1024+g*4+2);
     U vals[4]={q.x,q.y,q.z,q.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U b=(i<2?sc0:sc1)>>(8*(i&1));
       U s0=twice((b&255)<<7),s1=twice(((b>>16)&255)<<7),z=vals[i];
       mma(c[i],de4(z<<12,s0),de4(z<<4,s1),x0);
       mma(c[i],de4(z<<8,s0),de4(z,s1),x1);
     }
   }else{
     uint4 a,b;read8<Mode>(W+j*8192,lane,a,b);
     if((j&7)==grp)bs=load_scales<Mode>(scale+(j>>3)*2048+g*8);
     U scales[4]={bs.x,bs.y,bs.z,bs.w};
     U vals[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U sc=mulh(scales[i],0x5c005c00u);
       U s0=twice(sc),s1=twice(sc>>16);
       U u=vals[2*i],v=vals[2*i+1];
       mma(c[i],de8(u<<8,s0),de8(v<<8,s1),x0);
       mma(c[i],de8(u,s0),de8(v,s1),x1);
     }
   }
 }
}

template<int WARP,int S,int Mode>
__global__ void mix2(const Task* __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U* X,const U* W8,const unsigned short *s8,
 const U*W4,const unsigned short *s4,const float*g,const float*prob,half* y){
 constexpr int THREADS=32*WARP;
 constexpr int NT=32/WARP;
 int i=blockIdx.x/NT;
 if(i>=*count)return;
 const Task a=tasks[i];
 int t=threadIdx.x,part=t/THREADS,tid=t%THREADS,lane=t&31;
 int n64=blockIdx.x%NT*WARP+tid/32;
 int row=lane>>2;
 U mask=((row<4?a.lo:a.hi)>>(8*(row&3)))&255;
 int r=mask?row*8+__ffs(mask)-1:a.first;
 float c[4][4]={};
 int f=a.local4;
 if(f>=0){
    down<true,S,Mode>(W4+f*65536+n64*128,s4+f*16384+n64*32,X+r*128,part,c);
 }else{
    int e=mapped[a.first]+off;
    down<false,S,Mode>(W8+e*131072+n64*256,s8+e*4096+n64*64,X+r*128,part,c);
 }
 if constexpr(S>1){
   __shared__ float4 buf[S-1][4][THREADS];
   if(part){
    #pragma unroll
    for(int j=0;j<4;j++)buf[part-1][j][tid]=make_float4(c[j][0],c[j][1],c[j][2],c[j][3]);
   }
   __syncthreads();
   if(part)return;
   #pragma unroll
   for(int u=0;u<S-1;u++){
    #pragma unroll
    for(int j=0;j<4;j++){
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
     int out=dst*2048+n64*64+lane/4;
     float alpha=f>=0?g[f]*prob[dst]:1.f;
     #pragma unroll
     for(int j=0;j<4;j++){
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
 switch(split){
 case 1: mix13<4,0><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 2: mix13<4,1><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 3: mix13<4,2><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 4: mix13<4,3><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 5: mix13<4,4><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 6: mix13<4,5><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 7: mix13<4,6><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 9: mix13<4,8><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 case 10: mix13<4,9><<<256,256,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4); break;
 default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
extern "C" int w2x(const Task* tasks,const int* count,const int* mapped,int off,const U* X,const U* W8,
 const unsigned short *s8,const U* W4,const unsigned short *s4,const float*g,const float*prob,
 half* y,int which,cudaStream_t stream){
 switch(which){
 case 1:mix2<2,1,0><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 2:mix2<2,1,1><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 3:mix2<2,1,2><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 4:mix2<2,1,3><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 5:mix2<2,1,4><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 6:mix2<2,1,5><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 7:mix2<2,1,6><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 9:mix2<2,1,8><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 case 10:mix2<2,1,9><<<1024,64,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y); break;
 default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
