// H10 P7. The caller publishes both 8x512 packed sparse-attention lists
// using a symmetric memory barrier. Each GPU reads its own and its peer's
// 32 KiB and produces 8x512 sorted logical IDs before the retire barrier.
#include "selection.cuh"
struct Work {
    uint32_t h[2048],w[16],m[8];
    uint64_t top[512],eq[2048];
};

__device__ __forceinline__ uint32_t bnum(float v,float scale){
    if(!(v>0.f))return 0;
    int b=__float2int_rz(v*scale);
    return b<1?1:min(b,2047);
}

__device__ __forceinline__ float reduce_max(float v,uint32_t* w){
    int tid=threadIdx.x, lane=tid&31;
    #pragma unroll
    for(int s=16;s;s/=2)v=fmaxf(v,__shfl_xor_sync(0xffffffff,v,s));
    if(!lane)w[tid/32]=__float_as_uint(v);
    __syncthreads();
    float val=lane<16?__uint_as_float(w[lane]):0.f;
    #pragma unroll
    for(int s=8;s;s/=2)val=fmaxf(val,__shfl_xor_sync(0xffffffff,val,s));
    val=__shfl_sync(0xffffffff,val,0);
    __syncthreads();
    return val;
}

// Exact global order. All candidates fit by construction. A histogram chooses
// only the boundary bin. The 64-bit comparison handles *all* ties inside it.
template<int PER>
__device__ __forceinline__ void choose_compact(uint64_t (&items)[PER],int* out,Work& b){
    const int t=threadIdx.x,warp=t/32,lane=t&31;
    float mx=0;
    #pragma unroll
    for(int j=0;j<PER;j++)
        mx=fmaxf(mx,__uint_as_float(static_cast<uint32_t>(items[j]>>32)));
    #pragma unroll
    for(int j=0;j<4;j++)b.h[t+512*j]=0;
    mx=reduce_max(mx,b.w);
    const float scale=(mx>0.f && isfinite(2046.f/mx))?2046.f/mx:0.f;
    uint32_t bins[PER];
    #pragma unroll
    for(int j=0;j<PER;j++){
        bins[j]=bnum(__uint_as_float(static_cast<uint32_t>(items[j]>>32)),scale);
        if(items[j])atomicAdd(b.h+bins[j],1u);
    }
    __syncthreads();
    find_hist_thresh_512<4>(b.h,b.w,b.m,512,t,warp,lane);
    uint32_t tb=b.m[0];
    #pragma unroll
    for(int j=0;j<PER;j++)
        emit_bin_cand_512(items[j]!=0,bins[j],tb,items[j],b.m,b.top,b.eq,512,lane);
    __syncthreads();
    finish_cand_eq_512(b.eq,b.top,b.h,b.w,b.m,512,t,warp,lane);
    __syncthreads();
    finalize_topk_out_512(b.top,b.h,out,512,512,false,t);
}

template<bool HIST>
__global__ void join10(const uint64_t* first,const uint64_t* second,int* out){
    constexpr int N=512;
    int t=threadIdx.x, r=blockIdx.x;
    uint64_t pair[2]={first[r*N+t],second[r*N+t]};
    out+=r*N;
    if constexpr(HIST){
        __shared__ Work b;
        // A short row can have zero padding, encoded as sentinel 0.
        const int valid=__syncthreads_count(pair[0]!=0)+__syncthreads_count(pair[1]!=0);
        if(valid<=512){out[t]=t<valid?t:-1;return;}
        choose_compact(pair,out,b);
    }
}
extern "C" int merge_p7(const uint64_t* a,const uint64_t* b,int* ids,cudaStream_t st){
    join10<true><<<8,512,0,st>>>(a,b,ids);
    return cudaPeekAtLastError();
}
