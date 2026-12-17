// H10 stage 6. All nonnegative FP32 scores are computed. Approximation applies
// only to the initial filter and is guarded by an exact retry on each failed row.
// No allocation, no host read or added persistent state inside the engine.
#include "selection.cuh"
constexpr int CAP=2048;
struct alignas(16) Meta { float threshold; uint32_t count,bad,retry; };
#include "filter_wmma.cuh"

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

// Threshold by sample order statistic using 2,048 monotonic bins. Quantile is
// rounded down to its bucket boundary. The exact pass uses original FP32 values.
template<bool DENSE>
__device__ __forceinline__ float estimate(const float* row,int n,uint32_t* h,uint32_t* w,uint32_t* m){
    const int t=threadIdx.x;
    float v[8],mx=0;
    #pragma unroll
    for(int j=0;j<2;j++){
        const int i=t+512*j;
        const int start=DENSE?i*4:((2*i+1)*(n/4)/2048)*4;
        float4 tmp=__ldg(reinterpret_cast<const float4*>(row+start));
        v[4*j]=tmp.x;v[4*j+1]=tmp.y;v[4*j+2]=tmp.z;v[4*j+3]=tmp.w;
    }
    #pragma unroll
    for(int j=0;j<8;j++)mx=fmaxf(mx,v[j]);
    #pragma unroll
    for(int j=0;j<4;j++)h[t+512*j]=0;
    mx=reduce_max(mx,w);
    if(!(mx>0.f) || !isfinite(mx))return 0.f;
    const float scale=2046.f/mx;
    if(!isfinite(scale))return 0.f;
    #pragma unroll
    for(int j=0;j<8;j++)if(v[j]>0.f)atomicAdd(h+bnum(v[j],scale),1u);
    __syncthreads();
    const int rank=max(1,(4096*1024+n/2)/n);
    find_hist_thresh_512<4>(h,w,m,rank,t,t/32,t&31);
    float threshold=static_cast<float>(m[0])/scale;
    __syncthreads();
    return threshold;
}

__device__ __forceinline__ void choose_original(const float* row,int n,int* out,Work& b){
    int t=threadIdx.x;
    if(n<=512){out[t]=t<n?t:-1;return;}
    select_slice_unsorted_512(row,0,n,512,b.h,b.top,b.eq,b.w,b.m,t,t/32,t&31);
    __syncthreads();
    finalize_topk_out_512(b.top,b.h,out,512,512,false,t);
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

// A. Scoring stays unmodified. On a hit each full FP32 row is read once after
// the small sample. Warp-aggregated reservations avoid order-dependent truncation.
__global__ __launch_bounds__(512,2) void onepass(const float* scores,const int* vis,
                                      int* ids,int stride,Meta* stats){
    __shared__ Work b;
    const int r=blockIdx.x,t=threadIdx.x,lane=t&31,n=min(vis[r],stride);
    const float* row=scores+r*stride;
    int* out=ids+r*512;
    if(n<4096){if(t==0)stats[r]={0.f,0u,0u,1u};choose_original(row,n,out,b);return;}
    float th=estimate<false>(row,n,b.h,b.w,b.m);
    if(!t){b.m[0]=0;b.m[1]=0;}
    __syncthreads();
    // Warp-uniform outer loop and masked tails are required by ballot_sync.
    for(int base=0;base<n && th>0.f;base+=2048){
        int i=base+4*t;
        float4 tmp={-1.f,-1.f,-1.f,-1.f};
        if(i<stride)tmp=*reinterpret_cast<const float4*>(row+i);
        const float v[4]={tmp.x,tmp.y,tmp.z,tmp.w};
        #pragma unroll
        for(int j=0;j<4;j++){
            const bool valid=i+j<n;
            if(__any_sync(0xffffffff, valid && !isfinite(v[j])) && lane==0)
                atomicExch(&b.m[1],1u);
            warp_emit_u64(valid && v[j]>=th,pack_score_block(nonneg_score_key(v[j]),i+j),
                          &b.m[0],b.eq,CAP,lane);
        }
    }
    __syncthreads();
    const uint32_t nset=b.m[0],bad=b.m[1];
    const bool fail=bad || nset<512 || nset>CAP;
    if(!t)stats[r]={th,nset,bad,static_cast<uint32_t>(fail)};
    __syncthreads();
    if(fail){choose_original(row,n,out,b);return;}
    uint64_t items[4];
    #pragma unroll
    for(int j=0;j<4;j++)items[j]=(t+512*j<nset)?b.eq[t+512*j]:0;
    __syncthreads();
    choose_compact(items,out,b);
}

__global__ __launch_bounds__(512,2) void sample_cut(const float* buf,int stride,
                                         const int* vis,Meta* stats){
    __shared__ uint32_t h[2048],w[16],m[8];
    int r=blockIdx.x, n=min(vis[r],stride);
    float th=vis[r&~15]>=4096?estimate<true>(buf+r*stride,n,h,w,m):0.f;
    if(!threadIdx.x)stats[r]={th,0u,0u,0u};
}

__global__ __launch_bounds__(512,2) void finish_accepted(const float* buf,
                                               int stride,int* ids,Meta* stats){
    __shared__ Work b;
    int r=blockIdx.x,t=threadIdx.x;
    uint32_t n=stats[r].count;
    if(n<512 || n>CAP || stats[r].bad){
        if(!t)atomicExch(&stats[r&~15].retry,1u);
        return;
    }
    auto row=reinterpret_cast<const uint64_t*>(buf+r*stride);
    uint64_t items[4];
    #pragma unroll
    for(int j=0;j<4;j++)items[j]=(t+512*j<n)?row[t+512*j]:0;
    choose_compact(items,ids+512*r,b);
}
__global__ __launch_bounds__(512,2) void finish_retry(const float* buf,int stride,
                                      const int* vis,int* ids,const Meta* stats){
    int r=blockIdx.x;
    if(stats[r].count>=512 && stats[r].count<=CAP && !stats[r].bad)return;
    __shared__ Work b;
    choose_original(buf+r*stride,min(vis[r],stride),ids+512*r,b);
}

// Selected on H9's calibrated ORDER=2 fast path only. Replayed tiles retain the
// exact original Q and pitch so the dot products are not re-associated.
extern "C" int pre10(const half* q,const half* k,const int* table,const int* vis,
                         float* buf,int* ids,Meta* stats,int rows,int width,int kb,
                         int page,int mode,cudaStream_t st) {
    if(rows<=0 || rows>4096 || width<4096 || width>1048576 ||
       page%64 || kb%8 || width%64 || rows%16 || page<=0)return -1;
    dim3 all(width/64,rows/16),sample(64,rows/16);
    if(mode==1){
        onepass<<<rows,512,0,st>>>(buf,vis,ids,width,stats);
    }else if(mode==2){
        filter_wmma<1,2,0><<<sample,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
        sample_cut<<<rows,512,0,st>>>(buf,width,vis,stats);
        filter_wmma<1,2,1><<<all,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
        finish_accepted<<<rows,512,0,st>>>(buf,width,ids,stats);
        filter_wmma<1,2,2><<<all,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
        finish_retry<<<rows,512,0,st>>>(buf,width,vis,ids,stats);
    }else if(mode==3){
        filter_wmma<1,2,3><<<all,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
    }else return -2;
    return cudaPeekAtLastError();
}


// Stage 7. Both sources can be contiguous NCCL outputs OR symmetric P2P
// pointers. The Python wrapper establishes publish/retire barriers per layer.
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
    }else{
        using Sort=cub::BlockRadixSort<uint64_t,N,2>;
        __shared__ typename Sort::TempStorage tmp;
        __shared__ uint32_t ids[N];
        Sort(tmp).SortDescendingBlockedToStriped(pair);
        ids[t]=uint32_t(unpack_block(pair[0]));
        __syncthreads();
        bitonic_sort_512<uint32_t,true>(ids,N,t);
        out[t]=static_cast<int>(ids[t]);
    }
}
extern "C" int merge10(const uint64_t* a,const uint64_t* b,int* ids,int mode,cudaStream_t st){
    if(mode==0)join10<false><<<8,512,0,st>>>(a,b,ids);
    else if(mode==1)join10<true><<<8,512,0,st>>>(a,b,ids);
    else return -1;
    return cudaPeekAtLastError();
}


// Per-request aggregate only for a separate diagnostic pass. No atomics in
// score path beyond Warp group reserve. No readback until request boundary.
__global__ void audit_count(const Meta* m,int rows,unsigned long long* dest,int mode){
    for(int row=blockIdx.x*blockDim.x+threadIdx.x;row<rows;row+=gridDim.x*blockDim.x){
        uint32_t n=m[row].count;
        atomicAdd(dest+0,1ULL);
        atomicAdd(dest+1,(unsigned long long)n);
        if(n<512)atomicAdd(dest+2,1ULL);
        if(n>CAP)atomicAdd(dest+3,1ULL);
        if(m[row].bad)atomicAdd(dest+4,1ULL);
        if(mode==2?m[row&~15].retry:m[row].retry)atomicAdd(dest+5,1ULL);
    }
}
extern "C" int audit10(const Meta* m,int rows,unsigned long long* dest,int mode,cudaStream_t st){
    audit_count<<<(rows+127)/128,128,0,st>>>(m,rows,dest,mode);
    return cudaPeekAtLastError();
}

// Optional S-graph lab markers. Read only a single GPU's own clock deltas.
// Producer and consumer work are serialized by the owning CUDA stream.
__global__ void ticks10(unsigned* cursor,unsigned long long* values,int step,int cap){
    if(threadIdx.x==0){
        unsigned slot=*cursor;
        if(!step)*cursor=slot+1;
        else --slot;
        if(slot<static_cast<unsigned>(cap)){
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            values[slot*5+step]=t;
        }
    }
}
extern "C" int mark10(unsigned* cursor,unsigned long long* values,int step,int cap,cudaStream_t st){
    ticks10<<<1,32,0,st>>>(cursor,values,step,cap);
    return cudaPeekAtLastError();
}

