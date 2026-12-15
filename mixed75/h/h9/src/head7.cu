// Seven K7 queries and 16 sampled dictionary rows per warp on SM75.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
using U=unsigned;
struct F {
 float a=0,b=0,c=0,d=0;
 __device__ __forceinline__ void step(U lo,U hi,U x){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
      :"+f"(a),"+f"(b),"+f"(c),"+f"(d):"r"(lo),"r"(hi),"r"(x));
 }
};
template<int W,int PREF>
__global__ void index7(const half* __restrict__ x,const half* __restrict__ w,
                       const int * __restrict__ ids,half* __restrict__ y,int n){
 const int lane=threadIdx.x&31, row=lane>>2,p=lane&3;
 const int col=(blockIdx.x*W+threadIdx.x/32)*16;
 if(col>=n)return;
 const U* lo=(const U*)w+ids[col+row]*1024+p;
 const U* hi=(const U*)w+ids[col+row+8]*1024+p;
 const U* xx=(const U*)x+(row%7)*1024+p;
 F f;
 if constexpr(PREF==0){
   #pragma unroll 8
   for(int k=0;k<1024;k+=4) f.step(lo[k],hi[k],row<7?xx[k]:0u);
 }else{
   #pragma unroll 2
   for(int k=0;k<1024;k+=PREF*4){
      U a[PREF],b[PREF],u[PREF];
      #pragma unroll
      for(int j=0;j<PREF;j++){
        a[j]=lo[k+4*j];b[j]=hi[k+4*j];u[j]=row<7?xx[k+4*j]:0u;
      }
      #pragma unroll
      for(int j=0;j<PREF;j++)f.step(a[j],b[j],u[j]);
   }
 }
 half* out=y+p*2*n+col+row;
 out[0]=__float2half_rn(f.a);
 out[8]=__float2half_rn(f.c);
 if(p<3){out[n]=__float2half_rn(f.b);out[n+8]=__float2half_rn(f.d);}
}
extern "C" int run7(const half*x,const half*w,const int*ids,half*y,int n,int v,cudaStream_t st) {
 if(n%16||n<16)return -1;
 #define K(V,W,P) case V:index7<W,P><<<(n+16*W-1)/(16*W),W*32,0,st>>>(x,w,ids,y,n);break
 switch(v){
   K(0,1,0);K(1,2,0);K(2,4,0);K(3,1,4);K(4,1,8);K(5,2,8);K(6,4,8);K(7,1,16);default:return -1;
 }
 return cudaPeekAtLastError();
}
template<typename T>
__global__ void recover(const T* idx,const int* map,int* target) {
 int i=threadIdx.x;
 if(i<112)target[i]=map[idx[i]];
}
extern "C" int recover7(const void*idx,const int*ids,int*out,int width,cudaStream_t st){
 if(width==4)recover<<<1,128,0,st>>>((const int*)idx,ids,out);
 else if(width==8)recover<<<1,128,0,st>>>((const int64_t*)idx,ids,out);
 else return -1;
 return cudaPeekAtLastError();
}
