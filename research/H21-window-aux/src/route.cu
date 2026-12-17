
// Internal H12 probe. Call the installed Seppia runtime via its public C++ ABI.
// The candidate independently implements a 256-expert, 64-id specialisation.
// Cache ownership stays with the existing Pool, including prefill/restore and checks.
#include "kernels/moe/cache.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>
namespace C=seppia::kernels::moe::cache;
struct Handle {
   C::Table table;
   decltype(&C::remap) remap;
   decltype(&C::fill) fill;
};
static Handle h[256]{};
extern "C" int keep_bind(int id,void* meta,int slots,void** src,void** dst,const size_t* stride,
        decltype(&C::bind) bind,decltype(&C::remap) remap,decltype(&C::fill) fill) try {
 if((unsigned)id>=256||!meta||!src||!dst||!stride||!bind||!remap||!fill||slots<64||slots>256)return -1;
 C::Table table=bind(meta,256,slots);
 if(table.expert_slot!=meta||table.slots!=slots||table.experts!=256||table.live_slots!=slots||
      reinterpret_cast<std::byte*>(table.stats)+sizeof(C::Stats)>static_cast<std::byte*>(meta)+8192)return -2;
 for(int i=0;i<4;i++){
   if(!src[i]||!dst[i]||!stride[i]||((uintptr_t(src[i])|uintptr_t(dst[i])|stride[i])&15))return -3;
   cudaPointerAttributes a,b;
   cudaError_t e=cudaPointerGetAttributes(&a,src[i]);if(e!=cudaSuccess)return e;
   e=cudaPointerGetAttributes(&b,dst[i]);if(e!=cudaSuccess)return e;
   if(a.type!=cudaMemoryTypeHost||!a.devicePointer||b.type!=cudaMemoryTypeDevice)return -4;
   table.planes[i]={static_cast<const std::byte*>(a.devicePointer),static_cast<std::byte*>(dst[i]),stride[i]};
 }
 table.plane_count=4;
 h[id]={table,remap,fill};
 return 0;
} catch(...) {return -5;}
extern "C" int keep_ref(int id,const int*logical,int*mapped,cudaStream_t stream) try {
 if((unsigned)id>=256||!h[id].remap||!h[id].fill)return -6;
 h[id].remap(h[id].table,logical,64,mapped,stream);
 h[id].fill(h[id].table,68,stream);
 return 0;
} catch(...) {return -7;}
extern "C" int keep_fill(int id,cudaStream_t stream) try {
 if((unsigned)id>=256||!h[id].fill)return -8;
 h[id].fill(h[id].table,68,stream);
 return 0;
} catch(...) {return -9;}

template<int Batch>
__device__ __noinline__ void transfer(const C::Table& table,int missing){
  for(int item=0;item<missing;item++){
    int expert=table.job_expert[item],slot=table.job_slot[item];
    #pragma unroll 1
    for(int plane=0;plane<4;plane++){
      auto p=table.planes[plane];
      const uint4* src=reinterpret_cast<const uint4*>(p.src+(size_t)expert*p.stride_bytes);
      uint4* dst=reinterpret_cast<uint4*>(p.dst+(size_t)slot*p.stride_bytes);
      const int total=(int)(p.stride_bytes/16);
      #pragma unroll 1
      for(int start=threadIdx.x;start<total;start+=Batch*256){
        uint4 v[Batch];
        #pragma unroll
        for(int i=0;i<Batch;i++)if(start+i*256<total)v[i]=__ldcs(src+start+i*256);
        #pragma unroll
        for(int i=0;i<Batch;i++)if(start+i*256<total)dst[start+i*256]=v[i];
      }
    }
  }
}
template<int Batch,bool Single>
__device__ __forceinline__ void replace(const C::Table& tab,const unsigned* fp8_masks,
   int missing,int first,int backup,bool need,int miss_rank,int *slots,
   int requested_id,int* mapped,uint32_t now){
  const int t=threadIdx.x,lane=t&31,warp=t>>5;
  const int live=(int)tab.ctl[3];
  __shared__ unsigned long long keys[256],minima[8];
  __shared__ int victims[64];
  unsigned long long mine=~0ull;
  if(t<live){
    int old=tab.slot_expert[t];
    bool pinned=old>=0&&(first==256?old==backup:
      (fp8_masks[old>>5]&(1u<<(old&31)))!=0u);
    if(!pinned){
      const uint32_t age=old<0?0u:tab.slot_stamp[t]+1u;
      mine=((unsigned long long)age<<32)|(unsigned)t;
    }
  }
  keys[t]=mine;
  __syncthreads();
  // Do not advance timestamps until every previous age has been read.
  if(need&&slots[t]>=0)tab.slot_stamp[slots[t]]=now;
  if(Single&&missing==1){
     #pragma unroll
     for(int d=16;d;d/=2){
       auto alt=__shfl_xor_sync(0xffffffffu,mine,d);
       mine=mine<alt?mine:alt;
     }
     if(!lane)minima[warp]=mine;
     __syncthreads();
     if(!t){
       #pragma unroll
       for(int j=1;j<8;j++)mine=mine<minima[j]?mine:minima[j];
       victims[0]=(int)(unsigned)mine;
     }
  }else if(mine!=~0ull){
    int rank=0;
    #pragma unroll 4
    for(int j=0;j<live;j++)rank+=keys[j]<mine;
    if(rank<missing)victims[rank]=t;
  }
  __syncthreads();
  if(need && slots[t]<0){
     const int slot=victims[miss_rank];
     const int old=tab.slot_expert[slot];
     // A pinned expert cannot be selected as a victim. The evicted owner is not requested.
     if(old>=0)tab.expert_slot[old]=-1;
     tab.expert_slot[t]=slot;
     tab.slot_expert[slot]=t;
     tab.slot_stamp[slot]=now;
     tab.job_expert[miss_rank]=t;tab.job_slot[miss_rank]=slot;
     slots[t]=slot;
  }
  __syncthreads();
  if(t<64)mapped[t]=slots[requested_id];
  if constexpr(Batch>0)transfer<Batch>(tab,missing);
}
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
template<int W,int Mode,bool Fuse,int Unroll,int Batch,bool Single,int Opt>
__global__ void keep8_kernel(const half* x, float* prob, int* expert, int* source, int renorm, const bool* pad,
    const int* fmt,int* logical,int* original, Task* tasks,int* n,int* stats,int fallback,__grid_constant__ const C::Table tab,int*mapped){
  constexpr bool QUICK=false;constexpr int NORMAL=0;
  const int t=threadIdx.x, w=t>>5;
  __shared__ unsigned used[2][256], counts[8], sm_id[64];
  __shared__ int first,slots[256];
  __shared__ unsigned fp8_masks[8];
  __shared__ int format[(Opt&1)?256:1];
  if constexpr(Opt&1)format[t]=fmt[t];
  const int sid=tab.expert_slot[t];
  const uint32_t now=tab.ctl[0]+1u;
  slots[t]=sid;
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
  const int f=(Opt&1)?format[t]:fmt[t];
  const unsigned active=__ballot_sync(0xffffffff,(lo|hi)!=0);
  const unsigned fp8=__ballot_sync(0xffffffff,(lo|hi)!=0 && f<0);

  const bool active8=(lo|hi)!=0 && f<0;
  const unsigned absent=__ballot_sync(0xffffffff,active8&&sid<0);
  if(!lane){
    counts[w]=__popc(active)|(__popc(fp8)<<8)|(__popc(absent)<<16);
    fp8_masks[w]=fp8;
    if(fp8){
      atomicMin(&first,w*32+__ffs(fp8)-1);
      if constexpr(!(Opt&2))atomicAdd(stats,__popc(fp8));
    }
    if constexpr(!(Opt&2))if(active!=fp8)atomicAdd(stats+1,__popc(active^fp8));
  }
  __syncthreads();
  int requested_id=0;
  if(t<64){
    bool valid=e<256, nv=valid && ((Opt&1)?format[e]:fmt[e])>=0;
    unsigned mv=__ballot_sync(0xffffffff,valid),mn=__ballot_sync(0xffffffff,nv);
    if(!lane)reinterpret_cast<uint2*>(n+2)[w]=make_uint2(mv,mn);
    requested_id=(!valid||nv)?(first==256?fallback:first):(int)e;
    logical[t]=requested_id;
  }
  unsigned before=0,total=0;
  #pragma unroll
  for(int j=0;j<8;j++){unsigned q=counts[j];if(j<w)before+=q;total+=q;}
  const unsigned lower=(1u<<lane)-1;
  int idx=(before&255)+__popc(active&lower);
  if(!t)*n=(int)(total&255);
  if(lo|hi)tasks[idx]={lo?__ffs(lo)-1:31+__ffs(hi),f,lo,hi};
  const bool none=first==256;
  const int requested=none?1:(int)((total>>8)&255);
  const int missing=none?int(slots[fallback]<0):int(total>>16);
  const bool need=none?t==fallback:active8;
  if(!t){
     if constexpr(Opt&2){
       unsigned nf=(total>>8)&255, nq=(total&255)-nf;
       if(nf)atomicAdd(stats,nf);
       if(nq)atomicAdd(stats+1,nq);
     }
     if(none)atomicAdd(stats+2,1);
     tab.ctl[0]=now;
     tab.ctl[2]=missing;
     tab.stats->hits+=(unsigned long long)(requested-missing);
     tab.stats->misses+=(unsigned long long)missing;
  }
  if(missing==0){
    if(need)tab.slot_stamp[sid]=now;
    if(t<64)mapped[t]=slots[requested_id];
    return;
  }
  const int miss_rank=none?0:int(before>>16)+__popc(absent&lower);
  // The slot count is at least 64. Every request set has <=64 distinct IDs,
  // so all missing experts can be inserted without displacing any active one.
  __syncthreads();
  replace<Batch,Single>(tab,fp8_masks,missing,first,fallback,need,miss_rank,slots,requested_id,mapped,now);
 }
}
extern "C" int keep_call(const half*x,float*p,int*id,int*src,int renorm,const bool*pad,
      const int* fmt,int* logical,int* original,Task* tasks,int* n,int* stats,int fallback,int table,int*mapped,int v,cudaStream_t stream){
 if((unsigned)table>=256 || !h[table].fill || (unsigned)fallback>=256 || !mapped)return -10;
#define PICK(k,b,s) case k:keep8_kernel<8,3,true,8,b,s,k><<<1,256,0,stream>>>(x,p,id,src,renorm,pad,fmt,logical,original,tasks,n,stats,fallback,h[table].table,mapped);break
 switch(v){
   PICK(1,4,true);PICK(2,4,true);PICK(3,4,true);
   default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
