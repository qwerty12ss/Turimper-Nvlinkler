// Keys (left,right) -> middle only from the same prompt and committed output.
// Zero in .y means empty. A complete key is checked on every hit.
static __device__ uint2 bridge20[8192];
static __device__ __constant__ int mode20;
__host__ __device__ inline unsigned span_key20(int left,int right){
    unsigned key=2166136261u;
    key=(key^(unsigned(left)+1u))*16777619u;
    key^=key>>16;
    key=(key^(unsigned(right)+1u))*16777619u;
    return key^(key>>16);
}
__host__ __device__ inline void learn20(uint2 *memory,int left,int mid,int right){
    if(unsigned(left)>=248320u||unsigned(mid)>=248320u||unsigned(right)>=248320u)return;
    unsigned h=span_key20(left,right);
    memory[h&8191]=make_uint2(h,unsigned(mid)+1u);
}
static inline void summarize20(uint2* memory,const int* ids,int count){
    for(int j=2;j<count;++j)learn20(memory,ids[j-2],ids[j-1],ids[j]);
}
__device__ __forceinline__ void commit20(int first,const int *out,int n){
    // One writer, chronological replacement in case of collisions.
    int seen=pol.seen?pol.seen:1;
    int left=pol.prev[1],mid=pol.seen?pol.prev[0]:first;
    #pragma unroll 1
    for(int k=0;k<n;++k){
        int right=out[k];
        if(seen>=2)learn20(bridge20,left,mid,right);
        ++seen;left=mid;mid=right;
    }
}
__device__ __forceinline__ int suggest20(int left,int current,const int *right,int lane){
    int guess=-1;
    if(lane<4){
        unsigned h=span_key20(left,right[lane]);
        uint2 x=bridge20[h&8191];
        if(h && x.x==h)guess=int(x.y)-1;
    }
    if(mode20==2){
        // Empty proposals and those absent from the current top 16 are skipped.
        int selected=-1;
        #pragma unroll
        for(int k=3;k>=0;k--){
            int b=__shfl_sync(0xffff,guess,k,16);
            if(__any_sync(0xffff,b>=0 && current==b))selected=b;
        }
        return selected;
    }
    unsigned keep=__ballot_sync(0xffff,guess>=0);
    return __shfl_sync(0xffff,guess,max(0,__ffs(keep)-1),16);
}
