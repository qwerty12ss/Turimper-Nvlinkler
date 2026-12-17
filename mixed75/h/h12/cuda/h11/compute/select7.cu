// Qwen4 H10, [8,256] FP16 without expert bias. Preserve rank-local softmax math.
// See vLLM topk_softmax_kernels.cu for reduction order and padding conventions.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cstdint>
template<int W,bool QUICK,int NORMAL>
__global__ void select7(const half* x, float* prob, int* expert, int* source, int renorm, const bool* pad) {
  constexpr unsigned FULL=0xffffffff;
  int lane=threadIdx.x&31, row=blockIdx.x*W+threadIdx.x/32;
  uint4 packed=reinterpret_cast<const uint4*>(x)[row*32+lane];
  unsigned words[4]={packed.x,packed.y,packed.z,packed.w}, keys[8];
  float val[8],peak=-CUDART_INF_F;
  #pragma unroll
  for(int j=0;j<8;++j){
    val[j]=__half2float(__ushort_as_half(words[j>>1]>>(16*(j&1))));
    peak=fmaxf(peak,val[j]);
  }
  #pragma unroll
  for(int d=16;d;d/=2)peak=fmaxf(peak,__shfl_xor_sync(FULL,peak,d));
  float sum=0;
  #pragma unroll
  for(int j=0;j<8;++j){
    val[j]=QUICK? __expf(val[j]-peak):expf(val[j]-peak);
    sum+=val[j];
  }
  #pragma unroll
  for(int d=16;d;d/=2)sum+=__shfl_xor_sync(FULL,sum,d);
  float inv=QUICK? __fdividef(1.f,sum):1.f/sum;
  #pragma unroll
  for(int j=0;j<8;++j){
    float z=val[j]*inv;
    keys[j]=isfinite(z)?__float_as_uint(z)+1u:1u;
  }
  unsigned picked=0;float chosen=0, selected=0;
  #pragma unroll 1
  for(int k=0;k<8;++k){
    unsigned key=keys[0];int slot=0;
    #pragma unroll
    for(int j=1;j<8;++j)if(keys[j]>key){key=keys[j];slot=j;}
    unsigned best=key;
    #pragma unroll
    for(int d=16;d;d/=2)best=max(best,__shfl_xor_sync(FULL,best,d));
    int winner=__ffs(__ballot_sync(FULL,key==best))-1;
    int pos=__shfl_sync(FULL,slot,winner);
    float z=__uint_as_float(best-1);
    selected+=z;
    if(lane==k){picked=winner*8+pos;chosen=z;}
    #pragma unroll
    for(int j=0;j<8;++j)if(lane==winner && slot==j)keys[j]=0;
  }
  if(lane<8){
    float den=selected>0?selected:1.f;
    float norm=NORMAL==0?chosen*(QUICK?__fdividef(1.f,den):1.f/den):(QUICK?__fdividef(chosen,den):chosen/den);
    prob[row*8+lane]=renorm?norm:chosen;
    expert[row*8+lane]=pad&&pad[row]?-1:int(picked);
    source[row*8+lane]=lane*8+row;
  }
}
extern "C" int top8(const half*x,float*p,int*id,int*src,int renorm,const bool*pad,int v,cudaStream_t stream){
#define PICK(N,W,Q,R) case N:select7<W,Q,R><<<8/W,32*W,0,stream>>>(x,p,id,src,renorm,pad);break
  switch(v){PICK(0,4,false,0);PICK(1,1,false,0);PICK(2,4,true,0);PICK(3,1,true,0);
           PICK(4,4,false,1);PICK(5,1,false,1);PICK(6,4,true,1);PICK(7,1,true,1);default:return -1;}
  return cudaPeekAtLastError();
}
