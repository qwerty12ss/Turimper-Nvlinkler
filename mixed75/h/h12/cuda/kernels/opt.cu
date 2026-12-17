#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_fp16.h>
#include <cstdint>

struct alignas(16) Task {int first,local4;unsigned lo,hi;};
__device__ __forceinline__ void cmp_swap(unsigned& a,unsigned& b,int& i,int& j){
  bool swap=(a<b)||(a==b && i>j);
  unsigned v=a;int x=i;
  a=max(a,b);b=min(v,b);i=swap?j:x;j=swap?x:j;
}
template<int W,int Mode,bool Fuse,int Unroll>
__global__ void select12(const half* x, float* prob, int* expert, int* source, int renorm, const bool* pad,
    const int* fmt,int* logical,int* original, Task* tasks,int* n,int* stats,int fallback){
  constexpr bool QUICK=false;constexpr int NORMAL=0;
  const int t=threadIdx.x, w=t>>5;
  __shared__ unsigned used[2][256], counts[8], sm_id[64];
  __shared__ int first;
  if constexpr(Fuse){used[0][t]=0;used[1][t]=0;if(!t)first=256;}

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
  int order[8];
  #pragma unroll
  for(int j=0;j<8;j++)order[j]=j;
  if constexpr(Mode==3){
    // Stable ordering by (decreasing value, increasing local index), 19 comparators.
    #define S(i,j) cmp_swap(keys[i],keys[j],order[i],order[j])
    S(0,2);S(1,3);S(4,6);S(5,7);
    S(0,4);S(1,5);S(2,6);S(3,7);
    S(0,1);S(2,3);S(4,5);S(6,7);
    S(2,4);S(3,5);
    S(1,4);S(3,6);
    S(1,2);S(3,4);S(5,6);
    #undef S
  }
  #pragma unroll Unroll
  for(int k=0;k<8;++k){
    unsigned key;int slot;
    if constexpr(Mode==0){
      key=keys[0];slot=0;
      #pragma unroll
      for(int j=1;j<8;++j)if(keys[j]>key){key=keys[j];slot=j;}
    }else if constexpr(Mode==3){
      key=keys[0];slot=order[0];
    }else{
      key=max(max(max(keys[0],keys[1]),max(keys[2],keys[3])),
              max(max(keys[4],keys[5]),max(keys[6],keys[7])));
      int mask=0;
      #pragma unroll
      for(int j=0;j<8;++j)mask |= (keys[j]==key ? 1<<j:0);
      slot=__ffs(mask)-1;
    }
    unsigned best=key;
    int winner,pos;
    if constexpr(Mode==2){
      int idx=lane*8+slot;
      #pragma unroll
      for(int d=16;d;d/=2){
        unsigned other=__shfl_xor_sync(FULL,best,d);
        int alt=__shfl_xor_sync(FULL,idx,d);
        idx=(other>best||(other==best&&alt<idx))?alt:idx;
        best=max(other,best);
      }
      winner=idx>>3;pos=idx&7;
    }else{
      #pragma unroll
      for(int d=16;d;d/=2)best=max(best,__shfl_xor_sync(FULL,best,d));
      winner=__ffs(__ballot_sync(FULL,key==best))-1;
      pos=__shfl_sync(FULL,slot,winner);
    }
    float z=__uint_as_float(best-1);
    selected+=z;
    if(lane==k){picked=winner*8+pos;chosen=z;}
    if constexpr(Mode==3){
      #pragma unroll
      for(int j=0;j<7;++j)if(lane==winner){keys[j]=keys[j+1];order[j]=order[j+1];}
      if(lane==winner)keys[7]=0;
    }else{
      #pragma unroll
      for(int j=0;j<8;++j)if(lane==winner&&slot==j)keys[j]=0;
    }
  }
  if constexpr(Fuse)__syncthreads();
  if(lane<8){
    float den=selected>0?selected:1.f;
    float norm=NORMAL==0?chosen*(QUICK?__fdividef(1.f,den):1.f/den):(QUICK?__fdividef(chosen,den):chosen/den);
    prob[row*8+lane]=renorm?norm:chosen;
    const int id=pad&&pad[row]?-1:int(picked);
    expert[row*8+lane]=id;
    if constexpr(Fuse){
      const int j=row*8+lane;
      sm_id[j]=(unsigned)id;
      if(original)original[j]=id;
      if((unsigned)id<256)atomicOr(&used[j>>5][id],1u<<(j&31));
    }
    source[row*8+lane]=lane*8+row;
  }
  if constexpr(Fuse){
    __syncthreads();
    unsigned e=(t<64)?sm_id[t]:256;
  const unsigned lo=used[0][t],hi=used[1][t];
  const int f=fmt[t];
  const unsigned active=__ballot_sync(0xffffffff,(lo|hi)!=0);
  const unsigned fp8=__ballot_sync(0xffffffff,(lo|hi)!=0 && f<0);
  if(!lane){
    counts[w]=__popc(active);
    if(fp8){
      atomicMin(&first,w*32+__ffs(fp8)-1);
      atomicAdd(stats,__popc(fp8));
    }
    if(active!=fp8)atomicAdd(stats+1,__popc(active^fp8));
  }
  __syncthreads();
  if(t<64){
    // n[0] remains the task count. n[2..5] are two uint2 masks of 32 slots each.
    bool valid=e<256, nv=valid && fmt[e]>=0;
    unsigned mv=__ballot_sync(0xffffffff,valid),mn=__ballot_sync(0xffffffff,nv);
    if(!lane)reinterpret_cast<uint2*>(n+2)[w]=make_uint2(mv,mn);
    logical[t]=(!valid||nv)?(first==256?fallback:first):(int)e;
  }
  if(!t && first==256)atomicAdd(stats+2,1);
  int idx=__popc(active&((1u<<lane)-1));
  #pragma unroll
  for(int j=0;j<8;j++)if(j<w)idx+=counts[j];
  if(t==255)*n=idx+int((lo|hi)!=0);
  if(lo|hi)tasks[idx]={lo?__ffs(lo)-1:31+__ffs(hi),f,lo,hi};
}
}
extern "C" int select12_call(const half*x,float*p,int*id,int*src,int renorm,const bool*pad,
      const int* fmt,int* logical,int* original,Task* tasks,int* n,int* stats,int fallback,int v,cudaStream_t stream){
#define PICK(N,W,M,F,U) case N:select12<W,M,F,U><<<8/W,32*W,0,stream>>>(x,p,id,src,renorm,pad,fmt,logical,original,tasks,n,stats,fallback);break
  if(v>=800 && ((unsigned)fallback>=256||!fmt||!logical||!tasks||!n||!stats))return cudaErrorInvalidValue;
  switch(v){
    PICK(101,1,0,false,1);
    PICK(108,1,0,false,8);
    PICK(111,1,1,false,1);
    PICK(118,1,1,false,8);
    PICK(121,1,2,false,1);
    PICK(128,1,2,false,8);
    PICK(131,1,3,false,1);
    PICK(138,1,3,false,8);
    PICK(401,4,0,false,1);
    PICK(408,4,0,false,8);
    PICK(411,4,1,false,1);
    PICK(418,4,1,false,8);
    PICK(421,4,2,false,1);
    PICK(428,4,2,false,8);
    PICK(431,4,3,false,1);
    PICK(438,4,3,false,8);
    PICK(801,8,0,true,1);
    PICK(808,8,0,true,8);
    PICK(811,8,1,true,1);
    PICK(818,8,1,true,8);
    PICK(821,8,2,true,1);
    PICK(828,8,2,true,8);
    PICK(831,8,3,true,1);
    PICK(838,8,3,true,8);
    default:return -1;
  }
  return cudaPeekAtLastError();
}
extern "C" int top8(const half*x,float*p,int*id,int*src,int renorm,const bool*pad,int v,cudaStream_t stream){
  if(v>=800)return cudaErrorInvalidValue;
  return select12_call(x,p,id,src,renorm,pad,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,0,v,stream);
}
