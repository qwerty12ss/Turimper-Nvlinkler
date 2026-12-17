// SM75 Qwen4 TP=2. The same 64-route plan is consumed by W13 and W2.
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
template<bool FP4, int S>
__device__ __forceinline__ void compute(const U * __restrict__ W,const unsigned short * __restrict__ scale,
 const U* __restrict__ X,float (&c)[4][4],int singleRow){
 int t=threadIdx.x,lane=t&31,g=lane>>2,pair=lane&3,grp=t>>6;
 // One warp handles n64. Each lane owns 8 columns and 2 positions.
 uint4 bs;
 #pragma unroll 4
 for(int j=grp;j<128;j+=S){
   int row=singleRow<0?g:singleRow;U x0=X[row*1024+j*8+pair],x1=X[row*1024+j*8+pair+4];
   if constexpr(FP4){
     uint4 q=*reinterpret_cast<const uint4*>(W+j*1024+lane*4);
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
     auto q=reinterpret_cast<const uint4*>(W+j*2048+lane*8);
     uint4 a=q[0],b=q[1];
     if((j&7)==grp)bs=*reinterpret_cast<const uint4*>(scale+(j>>3)*512+g*8);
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
template<int S>
__global__ void mix13(const Task * __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U *X,const U* W8,const unsigned short *s8,
 const U* W4,const unsigned short *s4,const float* glob,half* y8,half* y4){
 const int t=threadIdx.x,lane=t&31,part=t>>6,tid=t&63;
 int idx=blockIdx.x/4;
 if(idx>=*count)return;
 Task task=tasks[idx];
 int n64=2*(blockIdx.x%4)+((t>>5)&1);
 float c[4][4]={};
 int f=task.local4;bool single=__popc(task.lo)+__popc(task.hi)==1;
 bool four=f>=0;
 float alpha=1;
 if(four){
   alpha=glob[f];
   compute<true,S>(W4+f*131072+n64*128,s4+f*32768+n64*32,X,c,single?task.first>>3:-1);
 }else{
   int e=mapped[task.first]+off;
   compute<false,S>(W8+e*262144+n64*256,s8+e*8192+n64*64,X,c,single?task.first>>3:-1);
 }
 if constexpr(S>1){
   __shared__ float4 buf[S-1][4][64];
   // CTA-uniform branch AFTER all MMA. Reuse 1536 bytes of the normal 12 KiB buffer.
   if(single) {
     float2 *small=reinterpret_cast<float2*>(buf);
     int slot=task.first,row=slot>>3,z=row&1;
     bool keep=(lane&3)==(row>>1);
     int ix=(tid>>5)*32+(lane>>2);
     if(part && keep){
       #pragma unroll
       for(int j=0;j<4;j++)small[(part-1)*64+ix+j*8]=make_float2(c[j][z],c[j][2+z]);
     }
     __syncthreads();
     if(!part && keep){
       #pragma unroll
       for(int j=0;j<4;j++){
         float lo=c[j][z],hi=c[j][2+z];
         #pragma unroll
         for(int p=0;p<S-1;p++){
           float2 x=small[p*64+ix+j*8];
           lo+=x.x;hi+=x.y;
         }
         int idx=slot*512+n64*64+(lane>>2)+16*j;
         y8[idx]=__float2half_rn(lo*alpha);
         y8[idx+8]=__float2half_rn(hi*alpha);
       }
     }
     return;
   }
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
extern "C" int prepare13(const int*ids,const int*fmt,Task *task,int *count,cudaStream_t stream){
 order64<<<1,256,0,stream>>>(ids,fmt,task,count);
 return cudaPeekAtLastError();
}
extern "C" int w13(const Task *tasks,const int* count,const int* mapped,int off,const U*X,
 const U*W8,const unsigned short*s8,const U*W4,const unsigned short*s4,const float*g,
 half *y8,half *y4,int split,cudaStream_t stream){
 #define RUN(s) mix13<s><<<256,64*(s),0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,y8,y4)
 switch(split){
 case 1:RUN(1);break;
 case 2:RUN(2);break;
 case 4:RUN(4);break;
 case 8:RUN(8);break;
 default:return -1;
 }
 return cudaPeekAtLastError();
}


// A row is a top-8 slot, not the token number. A token cannot select an expert twice.
template<bool NV,int S>
__device__ __forceinline__ void down(const U* __restrict__ W,const unsigned short* __restrict__ scale,
 const U* __restrict__ X,int grp,float (&c)[4][4]){
 int lane=threadIdx.x&31,g=lane>>2,pair=lane&3;
 uint4 bs;
 #pragma unroll 4
 for(int j=grp;j<16;j+=S){
   U x0=X[j*8+pair],x1=X[j*8+pair+4];
   if constexpr(NV){
     uint4 q=*reinterpret_cast<const uint4*>(W+j*4096+lane*4);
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
     auto q=reinterpret_cast<const uint4*>(W+j*8192+lane*8);
     uint4 a=q[0],b=q[1];
     if((j&7)==grp)bs=*reinterpret_cast<const uint4*>(scale+(j>>3)*2048+g*8);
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

template<int WARP,int S>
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
    down<true,S>(W4+f*65536+n64*128,s4+f*16384+n64*32,X+r*128,part,c);
 }else{
    int e=mapped[a.first]+off;
    down<false,S>(W8+e*131072+n64*256,s8+e*4096+n64*64,X+r*128,part,c);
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

// Keep the two original rounding boundaries, including the final FP16 addition.
__global__ void sum8(const int*ids,const int*map,const float*prob,const half* y,half*out){
 int k=blockIdx.x*128+threadIdx.x,t=k>>11,h=k&2047;
 float a=0,b=0;
 #pragma unroll
 for(int j=0;j<8;j++){
   int r=t*8+j;
   unsigned id=ids[r];
   if(id<256){
    float z=__half2float(y[r*2048+h]);
    if(map[id]>=0)b+=z;else a=fmaf(z,prob[r],a);
   }
 }
 out[k]=__hadd(__float2half_rn(a),__float2half_rn(b));
}
extern "C" int w2(const Task* tasks,const int* count,const int* mapped,int off,const U* X,const U* W8,
 const unsigned short *s8,const U* W4,const unsigned short *s4,const float*g,const float*prob,
 half* y,int which,cudaStream_t stream){
 #define DOWN(w,s) mix2<w,s><<<(32/w)*64,32*w*s,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y)
 switch(which){
 case 11:DOWN(1,1);break;
 case 12:DOWN(1,2);break;
 case 21:DOWN(2,1);break;
 case 22:DOWN(2,2);break;
 case 41:DOWN(4,1);break;
 case 42:DOWN(4,2);break;
 default:return -1;
 }
 return cudaPeekAtLastError();
}
extern "C" int combine(const int*ids,const int*map,const float*prob,const half*y,half*out,cudaStream_t stream){
 sum8<<<128,128,0,stream>>>(ids,map,prob,y,out);
 return cudaPeekAtLastError();
}
