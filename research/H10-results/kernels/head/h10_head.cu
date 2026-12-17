// One warp, 16 vocabulary rows, 8 token rows. FP32 accumulators, FP16 exit.
// No pruning. Warp leaders atomically maximize a total-order key per 2048 IDs.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using U=unsigned;
constexpr int N=124160, K=2048, TILES=61;
__device__ __forceinline__ void step(float (&y)[4],U a,U b,U c) {
 asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
  :"+f"(y[0]),"+f"(y[1]),"+f"(y[2]),"+f"(y[3]):"r"(a),"r"(b),"r"(c));
}
__device__ __forceinline__ U key(half val,U id){
 U v=__half_as_ushort(val);
 if((v&32767)==0)v=0;
 U o=(v&32768)?(v^65535):(v^32768);
 return (o<<16)|(2047-(id&2047));
}
__device__ __forceinline__ float unpack(U a){
 U x=a>>16;
 return __half2float(__ushort_as_half((x&32768)?(x^32768):(x^65535)));
}
template<int B,int UNROLL,bool PACK>
__global__ void head10(const U* __restrict__ x,const U* __restrict__ w,U *keys,half *all) {
 const int lane=threadIdx.x&31,t=blockIdx.x*B+(threadIdx.x>>5);
 if(t>=N/16)return;
 const int row=t*16+(lane>>2),pair=lane&3;
 const U* h=x+(lane>>2)*1024+pair;
 float y[4]={};
 if constexpr(!PACK) {
    const U* r=w+row*1024+pair;
    #pragma unroll UNROLL
    for(int i=0;i<256;++i) step(y,r[4*i],r[4*i+8*1024],h[4*i]);
 } else {
    const uint4* start=(const uint4*)w+t*64*64+lane;
    #pragma unroll 2
    for(int i=0;i<64;i++){
       uint4 a=start[i*64],b=start[i*64+32];
       step(y,a.x,b.x,h[16*i]);step(y,a.y,b.y,h[16*i+4]);
       step(y,a.z,b.z,h[16*i+8]);step(y,a.w,b.w,h[16*i+12]);
    }
 }
 #pragma unroll
 for(int j=0;j<2;j++){
    half a=__float2half_rn(y[j]),b=__float2half_rn(y[j+2]);
    int token=2*pair+j;
    if(all) {all[token*N+row]=a;all[token*N+row+8]=b;}
    U best=max(key(a,row),key(b,row+8));
    #pragma unroll
    for(int i=16;i>=4;i/=2)best=max(best,__shfl_xor_sync(0xffffffff,best,i));
    if(lane<4)atomicMax(keys+token*TILES+(row>>11),best);
 }
}
__global__ void reduce10(const U *keys,float2 *tiles,float2 *out,int off){
  auto i=blockIdx.x,lane=threadIdx.x;
  U top=0,idx=0xffffffff;
  #pragma unroll
  for(U j=lane;j<TILES;j+=32){
    U a=keys[i*TILES+j],local=j*2048+2047-(a&2047);
    if(tiles)tiles[i*TILES+j]=make_float2(unpack(a),float(local));
    if((a>>16)>(top>>16) || ((a>>16)==(top>>16) && local<idx)){top=a;idx=local;}
  }
  #pragma unroll
  for(int s=16;s;s/=2) {
    auto u=__shfl_xor_sync(0xffffffff,top,s),k=__shfl_xor_sync(0xffffffff,idx,s);
    if((u>>16)>(top>>16)||((u>>16)==(top>>16)&&k<idx)){top=u;idx=k;}
  }
  if(lane==0)out[i]=make_float2(unpack(top),float(idx+off));
}
// Reorder once into 16x32 FP16 tiles. Used only in the microbenchmark.
__global__ void pack10(const U *w,uint4 *dst){
 int t=blockIdx.x,l=threadIdx.x;
 int base=t/64*16 +l/4;
 const U *p=w+base*1024+(t%64)*16+(l&3);
 dst[t*64+l]=make_uint4(p[0],p[4],p[8],p[12]);
}
extern "C" int prepack10(const U *w,uint4 *dst,cudaStream_t st) {
 pack10<<<(N/16)*64,64,0,st>>>(w,dst);
 return cudaGetLastError();
}
extern "C" int run10(const U *x,const U *w,U *keys,half *all,float2 *tiles,float2 *out,int off,int mode,cudaStream_t st) {
 auto rc=cudaMemsetAsync(keys,0,TILES*8*sizeof(U),st);
 if(rc!=cudaSuccess)return rc;
 #define CASE(i,b,u,p) case i:head10<b,u,p><<<(N/16+b-1)/b,32*b,0,st>>>(x,w,keys,all);break
 switch(mode){
 CASE(0,1,8,false);
 CASE(1,2,8,false);
 CASE(2,4,8,false);
 CASE(3,2,16,false);
 CASE(4,4,16,false);
 CASE(5,2,4,false);
 CASE(6,1,2,true);
 CASE(7,2,2,true);
 CASE(8,4,2,true);
 default:return -1;
 }
 rc=cudaGetLastError();if(rc!=cudaSuccess)return rc;
 reduce10<<<8,32,0,st>>>(keys,tiles,out,off);
 return cudaGetLastError();
}
