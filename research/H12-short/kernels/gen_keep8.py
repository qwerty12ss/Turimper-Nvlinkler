from pathlib import Path
import hashlib
root=Path(__file__).resolve().parents[3]
inc=root/'qwen4-fp8-sm75-tp2/.build/seppia/src/kernels/moe/cache.h'
assert hashlib.sha256(inc.read_bytes()).hexdigest()=='f851999eedd0e098fc5390115332ad049e6f87a61026a8a54143938e2ea163d5'
assert hashlib.sha256(Path('opt.cu').read_bytes()).hexdigest()=='3e5696106a124db625f426391f88bf9017c63fa8d9e9ee74016b3ec9aac95047'
m=Path('opt.cu').read_text()
a=r'''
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
'''
pre=m[:m.index('  if(!lane){\n    counts[w]')]
pre=pre.replace('template<int W,int Mode,bool Fuse,int Unroll>','template<int W,int Mode,bool Fuse,int Unroll,int Batch,bool Single>')
pre=pre.replace('__global__ void select12(', '__global__ void keep8_kernel(')
pre=pre.replace('int* stats,int fallback){','int* stats,int fallback,__grid_constant__ const C::Table tab,int*mapped){')
pre=pre.replace('  __shared__ int first;',r'''  __shared__ int first,slots[256];
  __shared__ unsigned fp8_masks[8];
  const int sid=tab.expert_slot[t];
  const uint32_t now=tab.ctl[0]+1u;
  slots[t]=sid;''')
a+=pre
a+=r'''
  const bool active8=(lo|hi)!=0 && f<0;
  const unsigned absent=__ballot_sync(0xffffffff,active8&&sid<0);
  if(!lane){
    counts[w]=__popc(active)|(__popc(fp8)<<8)|(__popc(absent)<<16);
    fp8_masks[w]=fp8;
    if(fp8){
      atomicMin(&first,w*32+__ffs(fp8)-1);
      atomicAdd(stats,__popc(fp8));
    }
    if(active!=fp8)atomicAdd(stats+1,__popc(active^fp8));
  }
  __syncthreads();
  int requested_id=0;
  if(t<64){
    bool valid=e<256, nv=valid && fmt[e]>=0;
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
#define PICK(k,b,s) case k:keep8_kernel<8,3,true,8,b,s><<<1,256,0,stream>>>(x,p,id,src,renorm,pad,fmt,logical,original,tasks,n,stats,fallback,h[table].table,mapped);break
 switch(v){
   PICK(1,0,false);PICK(2,0,true);
   PICK(3,4,false);PICK(4,4,true);
   PICK(5,8,false);PICK(6,8,true);
   PICK(7,16,false);PICK(8,16,true);
   default:return cudaErrorInvalidValue;
 }
#undef PICK
 return cudaPeekAtLastError();
}
'''
if __name__=='__main__':
    Path('keep8.cu').write_text(a)
    print(hashlib.sha256(a.encode()).hexdigest())
