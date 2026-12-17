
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

template<int WARP,int S,int Mode,bool Planar>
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
     if constexpr(Planar){
       struct alignas(16) V8 {half f[8];};
       V8 vec;
       #pragma unroll
       for(int j=0;j<4;j++){
         vec.f[j*2]=__float2half_rn(c[j][z]*alpha);
         vec.f[j*2+1]=__float2half_rn(c[j][2+z]*alpha);
       }
       reinterpret_cast<V8*>(y)[dst*256+n64*8+lane/4]=vec;
     } else {
       #pragma unroll
       for(int j=0;j<4;j++){
         int p=out+j*16;
         y[p]=__float2half_rn(c[j][z]*alpha);
         y[p+8]=__float2half_rn(c[j][2+z]*alpha);
       }
     }
     sel&=sel-1;
   }
 }
}

extern "C" int w2layout(const Task* tasks,const int* count,const int* mapped,int off,const U* X,const U* W8,
 const unsigned short *s8,const U* W4,const unsigned short *s4,const float*g,const float*prob,
 half* y,int which,cudaStream_t stream){

 #define DO(w,p) mix2<w,1,p,true><<<(32/w)*64,32*w,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y)
 switch(which){
   case 1:DO(1,0);break; case 11:DO(1,5);break;
   case 2:DO(2,0);break; case 12:DO(2,5);break;
   case 4:DO(4,0);break; case 14:DO(4,5);break;
   default:return cudaErrorInvalidValue;
 }
 #undef DO
 return cudaPeekAtLastError();
}
template<int N> struct alignas(2*N) Lane { half v[N]; };
template<int Width, int Kind, int B, int Restore>
__global__ void restore12(const int *__restrict__ ids,const int *__restrict__ fmt,
                       const int *__restrict__ logical,const int *__restrict__ count,
                       const float *__restrict__ prob,const Lane<Width> *__restrict__ y,
                       Lane<Width> *out){
  const int k=blockIdx.x*B+threadIdx.x;
  constexpr int STRIDE=2048/Width;
  int t=k/STRIDE,h=k%STRIDE;
  U valid=0,packed=0;
  if constexpr (Kind==2){
    uint2 masks=reinterpret_cast<const uint2*>(count+2)[t>>2];
    valid=masks.x>>((t&3)*8);
    packed=masks.y>>((t&3)*8);
  }
  float a[Width]={},b[Width]={};
  #pragma unroll
  for (int j=0;j<8;j++){
    int r=t*8+j;
    bool keep;
    U id=256;
    if constexpr (Kind==2)keep=valid&(1u<<j);
    else {id=(U)ids[r];keep=id<256;}
    if(keep){
      bool nv;
      if constexpr (Kind==2)nv=packed&(1u<<j);
      if constexpr (Kind==1)nv=id!=(U)logical[r];
      if constexpr (Kind==0)nv=fmt[id]>=0;
      Lane<Width> z=y[r*STRIDE+h];
      #pragma unroll
      for (int e=0;e<Width;e++){
        float f=__half2float(z.v[e]);
        if(nv)b[e]=__fadd_rn(b[e],f);else a[e]=__fmaf_rn(f,prob[r],a[e]);
      }
    }
  }
  Lane<Width> ans;
  #pragma unroll
  for(int e=0;e<Width;e++)
    ans.v[e]=__hadd(__float2half_rn(a[e]),__float2half_rn(b[e]));
  const int base=k*Width;
  if constexpr (Restore==0) {
     #pragma unroll
     for(int e=0;e<Width;e++){
       int f=(base&~63)+((base&7)+e)*8+((base>>3)&7);
       reinterpret_cast<half*>(out)[f]=ans.v[e];
     }
  }else if constexpr (Restore==1){
     __shared__ __align__(16) unsigned short buf[B*Width];
     #pragma unroll
     for(int e=0;e<Width;e++){
       int f=((threadIdx.x*Width)&~63)+((base&7)+e)*8+((base>>3)&7);
       buf[f]=__half_as_ushort(ans.v[e]);
     }
     __syncthreads();
     out[k]=reinterpret_cast<Lane<Width>*>(buf)[threadIdx.x];
  }else if constexpr (Restore==2){
     __shared__ __align__(16) unsigned short buf[B*Width];
     reinterpret_cast<Lane<Width>*>(buf)[threadIdx.x]=ans;
     __syncthreads();
     #pragma unroll
     for(int e=0;e<Width;e++){
       int f=((threadIdx.x*Width)&~63)+((base&7)+e)*8+((base>>3)&7);
       ans.v[e]=__ushort_as_half(buf[f]);
     }
     out[k]=ans;
  }
}

extern "C" int sumlayout(const int *ids,const int *fmt,const int *logical,
                            const int *count,const float *prob,const half *y,
                            half *out,int which,cudaStream_t st) {
#define GO(K,W,B,R) case (R)*100000+(K)*10000+(W)*1000+B: \
     restore12<W,K,B,R><<<16384/W/B,B,0,st>>>(ids,fmt,logical,count,prob,\
                          (const Lane<W>*)y,(Lane<W>*)out);break;
#define TEST(K,R) GO(K,1,128,R) GO(K,2,64,R) GO(K,2,128,R) GO(K,4,32,R) GO(K,4,64,R)
#define GROUP(R) TEST(0,R) TEST(1,R) TEST(2,R)
 switch(which){GROUP(0) GROUP(1) GROUP(2) default:return cudaErrorInvalidValue;}
#undef TEST
#undef GO
#undef GROUP
 return cudaPeekAtLastError();
}
