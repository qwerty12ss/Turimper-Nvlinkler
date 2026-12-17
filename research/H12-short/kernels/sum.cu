// H11K, 8 query positions × 8 expert slots × 2048 features.
// Source route_masks.cuh is generated from the unmodified H5 join64 implementation.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "route_masks.cuh"

using U=unsigned;
template<int N> struct alignas(2*N) Lane { half v[N]; };
template<int Width, int Kind, int B>
__global__ void sum12(const int *__restrict__ ids,const int *__restrict__ fmt,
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
  out[k]=ans;
}
extern "C" int sum12_launch(const int *ids,const int *fmt,const int *logical,
                            const int *count,const float *prob,const half *y,
                            half *out,int which,cudaStream_t st) {
#define GO(K,W,B) case (K)*10000+(W)*1000+B: \
     sum12<W,K,B><<<16384/W/B,B,0,st>>>(ids,fmt,logical,count,prob,\
                          (const Lane<W>*)y,(Lane<W>*)out);break;
#define TEST(K) GO(K,1,128) GO(K,2,64) GO(K,2,128) GO(K,4,32) GO(K,4,64)
 switch(which){TEST(0) TEST(1) TEST(2) default:return cudaErrorInvalidValue;}
#undef TEST
#undef GO
 return cudaPeekAtLastError();
}
