#include "../../batch/radix.cuh"
// The sample estimates a floor only. Exact selection runs on ALL scores
// meeting it or on the complete causal row if the estimate is unsuitable.
namespace wide_radix {
template<int S,int WIDTH,int LIMIT,int R>
__global__ void shortlist(const float* scores,int stride,int first,int *out,int *stats){
    __shared__ Work w;
    __shared__ float pool[LIMIT];
    __shared__ int count;
    int n=first+blockIdx.x+1;
    if(n<=TOP)return;
    const int t=threadIdx.x;
    scores+=size_t(stride)*blockIdx.x;
    out+=blockIdx.x*TOP;
    int sample=min(LIMIT,(n/S/WIDTH)*WIDTH);
    if(!t){w.need=R;w.bits=0;w.start=0;count=0;}
    // Sample complete small groups in different parts of each row.
    int offset=WIDTH*(blockIdx.x%S);
    for(int j=t;j<sample;j+=T)pool[j]=scores[(j/WIDTH)*S*WIDTH+offset+j%WIDTH];
    __syncthreads();
    if(sample>=R){
        step<20,12,false>(pool,sample,w);
        step<10,10,false>(pool,sample,w);
        unsigned floor=w.bits;
        for(int i=t;i<n;i+=T){
            float v=scores[i];
            bool pass=nano_index::key(v)>=floor;
            unsigned mask=__ballot_sync(__activemask(),pass);
            if(!pass)continue;
            int base=0;
            if((t&31)==__ffs(mask)-1)base=atomicAdd(&count,__popc(mask));
            base=__shfl_sync(mask,base,__ffs(mask)-1);
            int k=base+__popc(mask&((1u<<(t&31))-1));
            if(k<LIMIT)pool[k]=v;
        }
    }
    __syncthreads();
    int total=count;
    bool ok=total>=TOP && total<=LIMIT;
    if(!t){
        w.bits=0;w.need=TOP;
        if(stats)stats[blockIdx.x]=total;
    }
    __syncthreads();
    // Never discard candidates on overflow or underflow. The final pass
    // scans the original row so all ties are resolved by ascending index.
    const float* chosen=ok?pool:scores;
    int m=ok?total:n;
    step<20,12,false>(chosen,m,w);
    step<10,10,false>(chosen,m,w);
    step<0,10,false>(chosen,m,w);
    emit<8>(scores,n,out,w);
}
}
extern "C" int sample_select(int variant,int rows,int first,int stride,const float* scores,int* out,int* stats,cudaStream_t stream){
    if(stride%4)return -1;
#define GO(S,W,L,R) wide_radix::shortlist<S,W,L,R><<<rows,512,0,stream>>>(scores,stride,first,out,stats)
    switch(variant){
        case 0: GO(64,8,4000,44);break;
        case 1: GO(64,2,4000,44);break;
        case 2: GO(32,8,8128,92);break;
        case 3: GO(64,8,6144,52);break;
        default:return -1;
    }
    #undef GO
    return int(cudaGetLastError());
}
