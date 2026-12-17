#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
namespace j19 {
__device__ __forceinline__ half logistic(half x){
 return __float2half_rn(1.f/(1.f+expf(-__half2float(x))));
}
__global__ void pointwise(const half* gate,const half* shared,const half* result,half* output){
 int i=blockIdx.x*128+threadIdx.x;
 output[i]=__hadd_rn(__hmul_rn(logistic(gate[i/2048]),shared[i]),result[i]);
}
__global__ void checkSig(const half* x,half* out){int i=blockIdx.x*128+threadIdx.x;out[i]=logistic(x[i]);}
extern "C" int exhaustive(const half*input,half*output,cudaStream_t stream){
 checkSig<<<512,128,0,stream>>>(input,output);return cudaPeekAtLastError();
}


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

template<bool NV,bool Gate,int F,int Kind,int Unroll,int Mode,int Pack,int Skip>
__device__ __forceinline__ void project(const U* __restrict__ W,const unsigned short* __restrict__ scale,
 const U* __restrict__ X,int grp,bool live,const Tile<F,Kind>& tile,float (&c)[4/F][4]){
  constexpr int S=Gate?4:1;
  constexpr int L=4/F;
  constexpr int N=Gate?512:2048;
  constexpr int T=Gate?128:16;
  const int pair=threadIdx.x&3;
  const int g=tile.prev_g, lane=tile.prev_lane,start=tile.start;
  uint2 bs;
  uint4 next;
  #pragma unroll Unroll
  for(int j=grp;j<T;j+=S){
    U x0=0,x1=0;
    if(!Skip||live){
      if constexpr(Pack==0){
          x0=load_input<Mode>(X+j*8+pair);
          x1=load_input<Mode>(X+j*8+pair+4);
      }else if constexpr(Pack==1){
          const U *p=X+j*8+pair*2;
          uint2 a;
          if constexpr(Mode==5)
             asm("ld.global.L1::evict_last.v2.u32 {%0,%1},[%2];":"=r"(a.x),"=r"(a.y):"l"(p));
          else a=*reinterpret_cast<const uint2*>(p);
          x0=a.x;x1=a.y;
      }else{
          if(!(j&1)){
             const U *p=X+(j>>1)*16+pair*4;
             if constexpr(Mode==5)
                asm("ld.global.L1::evict_last.v4.u32 {%0,%1,%2,%3},[%4];":
                  "=r"(next.x),"=r"(next.y),"=r"(next.z),"=r"(next.w):"l"(p));
             else next=*reinterpret_cast<const uint4*>(p);
          }
          x0=(j&1)?next.z:next.x;
          x1=(j&1)?next.w:next.y;
      }
    }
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


template<int Pack,int Skip,int Depth,int Mode,int NW,bool PREF,int LAYOUT,int EARLY>
__global__ void __launch_bounds__(32*NW,(NW<=16?2:1)) grouped2(const Task* __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U* X,const U* W8,const unsigned short *s8,
 const U*W4,const unsigned short *s4,const float*g,const float*prob,half* output,half* audit,const half* gate,const half* shared){
 constexpr int F=4,Warps=NW,Wide=1,Shift=0;
 constexpr int L=4/F,N=64/F,H=8/F;
 using Elem=typename std::conditional<Wide,float,half>::type;
 __shared__ Elem values[64][N];
 const int t=threadIdx.x,lane=t&31,warp=t>>5;
 const int n64=blockIdx.x/F,sub=blockIdx.x%F;
 const int total=*count,phase=Shift?((total*(blockIdx.x&31))>>5):0;
 Tile<F,LAYOUT> tile(sub,lane);
 #pragma unroll 1
 for(int q=warp;q<total;q+=Warps){
    const int start=q+phase;
    const int index=start>=total?start-total:start;
    const Task a=tasks[index];
    const int row=lane>>2;
    U mask=((row<4?a.lo:a.hi)>>(8*(row&3)))&255;
    int r=mask?row*8+__ffs(mask)-1:a.first;
    float c[L][4]={};
    const int f=a.local4;
    if(f>=0){
        project<true,false,F,LAYOUT,Depth,Mode,Pack,Skip>(W4+f*65536+n64*128,
                    s4+f*16384+n64*32,X+r*128,0,mask!=0,tile,c);
    }else{
        const int e=mapped[a.first]+off;
        project<false,false,F,LAYOUT,Depth,Mode,Pack,Skip>(W8+e*131072+n64*256,
                    s8+e*4096+n64*64,X+r*128,0,mask!=0,tile,c);
    }
    const U bits=((lane&3)<2?a.lo:a.hi)>>(16*(lane&1));
    #pragma unroll
    for(int z=0;z<2;z++){
      U sel=(bits>>(z*8))&255;
      while(sel){
        int dst=((lane&3)*2+z)*8+__ffs(sel)-1;
        float alpha=f>=0?g[f]*prob[dst]:1.f;
        #pragma unroll
        for(int j=0;j<L;j++){
           const int p=tile.prev_g%H + (tile.start+j)*2*H;
           half x=__float2half_rn(c[j][z]*alpha);
           half y=__float2half_rn(c[j][2+z]*alpha);
           if constexpr(Wide){
              values[dst][p]=__half2float(x);
              values[dst][p+H]=__half2float(y);
           }else{
              values[dst][p]=x;
              values[dst][p+H]=y;
           }
           if(audit){
              int i=dst*2048+n64*64+tile.out+16*j;
              audit[i]=x;
              audit[i+8]=y;
           }
        }
        sel&=sel-1;
      }
    }
 }
 float prec[8]={}; uint2 bits2={};
 if constexpr(PREF){
   bits2=reinterpret_cast<const uint2*>(count+2)[((t/N)%8)>>2];
   #pragma unroll
   for(int j=0;j<8;j++)prec[j]=prob[(t/N%8)*8+j];
 }
 int ix=t%N;
 int u=(t/N%8)*2048+n64*64+sub*H+(ix/H)*8+ix%H;
 half gate0,share0;
 if constexpr(EARLY) {
   gate0=gate[t/N%8];
   share0=shared[u];
 }
 __syncthreads();
 if(t<N*8){
   int row=t/N,col=t%N;
   uint2 m=PREF?bits2:reinterpret_cast<const uint2*>(count+2)[row>>2];
   unsigned keep=m.x>>(8*(row&3));
   unsigned nv=m.y>>(8*(row&3));
   float a=0,b=0;
   #pragma unroll
   for(int j=0;j<8;j++){
     int r=row*8+j;
     if(keep&(1u<<j)){
       float f;
       if constexpr(Wide)f=values[r][col];
       else f=__half2float(values[r][col]);
       if(nv&(1u<<j))b=__fadd_rn(b,f);
       else a=__fmaf_rn(f,PREF?prec[j]:prob[r],a);
     }
   }
   int feature=n64*64 + sub*H + (col/H)*8 + col%H;
   half z=__hadd_rn(__float2half_rn(a),__float2half_rn(b));
   if constexpr(!EARLY){gate0=gate[row];share0=shared[u];}
   output[row*2048+feature]=__hadd_rn(__hmul_rn(logistic(gate0),share0),z);
 }
}

extern "C" int joined(const half*gate,const half*shared,half*result,const Task*tasks,const int*count,const int*mapped,int off,
 const U*X,const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*glob,
 const float*prob,half*output,half*audit,int key,cudaStream_t stream){


#define RUN(v,p) grouped2<1,1,8,2,16,p,0,v><<<128,512,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,glob,prob,output,audit,gate,shared)
 switch(key){
  case 1:RUN(0,false);break;
  case 2:RUN(1,false);break;
  case 3:pointwise<<<128,128,0,stream>>>(gate,shared,result,output);break;
  case 4:RUN(1,true);break;
  default:return cudaErrorInvalidValue;
 }
 return cudaPeekAtLastError();
}
}
