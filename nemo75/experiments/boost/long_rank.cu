#include "../../batch/radix.cuh"
// A sample chooses an initial lower bound. Keep positions and FP32 scores
// together in ascending position order. Under/overflow uses full selection.
namespace wide_radix {
template <int Shift, int Width, int GROUP,int SAMPLE>
__device__ __forceinline__ void sampled(const float *scores, int n, Work &w) {
    constexpr int bins = 1 << Width;
    constexpr int items = bins / T;
    constexpr unsigned mask = unsigned(0xffffffffull << (Shift + Width));
    int t = threadIdx.x;
    unsigned match = w.bits;
    int need = w.need;
#pragma unroll
    for (int j = 0; j < items; j++)
        w.hist[t + T * j] = 0;
    __syncthreads();
    const int groups=SAMPLE/GROUP;
    int offset=(blockIdx.x*23u)%max(1u,unsigned(n/SAMPLE));
    for (int j=t;j<SAMPLE;j+=T) {
        unsigned tile=j/GROUP;
        int i=min(n-1,int((tile*unsigned(n/GROUP))/groups)*GROUP+j%GROUP+offset);
        unsigned x = nano_index::key(scores[i]);
        if ((x & mask) != match)
            continue;
        int digit = (x >> Shift) & (bins - 1);
        if constexpr (false) {
            unsigned lanes = __match_any_sync(__activemask(), digit);
            if ((t & 31) == __ffs(lanes) - 1)
                atomicAdd(&w.hist[digit], __popc(lanes));
        } else
            atomicAdd(&w.hist[digit], 1);
    }
    __syncthreads();
    int counts[items], total = 0;
#pragma unroll
    for (int j = 0; j < items; j++) {
        counts[j] = w.hist[bins - 1 - t * items - j];
        total += counts[j];
    }
    int before = exclusive(total, w.sums);
    if (before < need && before + total >= need) {
#pragma unroll
        for (int j = 0; j < items; j++) {
            if (before < need && before + counts[j] >= need) {
                w.bits = match | (unsigned(bins - 1 - t * items - j) << Shift);
                w.need = need - before;
            }
            before += counts[j];
        }
    }
    __syncthreads();
}

constexpr int CAP=3968;
template<int V,int GROUP,int SAMPLE>
__global__ void compact(const float *scores,int stride,int first,int *out,int *stats) {
    __shared__ Work w;
    __shared__ __align__(16) float buf[2*CAP];
    __shared__ int size;
    const int n=first+blockIdx.x+1;
    if(n<=TOP)return;
    const int t=threadIdx.x;
    scores+=size_t(stride)*blockIdx.x;
    out+=blockIdx.x*TOP;
    if(!t) {
        w.need=max(1,(SAMPLE*2850+n/2)/n);
        w.bits=0;w.start=0;
        size=0;
    }
    __syncthreads();
    sampled<20,12,GROUP,SAMPLE>(scores,n,w);
    sampled<10,10,GROUP,SAMPLE>(scores,n,w);
    unsigned limit=w.bits;
    int *ids=reinterpret_cast<int*>(buf+CAP);
    __syncthreads();
    // Compact the causal row. One shared prefix scan per V*T elements.
    for(int base=0;base<n;base+=V*T) {
        unsigned mask=0;
        int i=base+t*V;
        float4 vals[V/4];
#pragma unroll
        for(int j=0;j<V;j+=4){
            float4 a={};
            if(i+j+3<n) a=*reinterpret_cast<const float4*>(scores+i+j);
            else if(i+j<n) {
#pragma unroll
                for(int l=0;l<4;l++) if(i+j+l<n)reinterpret_cast<float*>(&a)[l]=scores[i+j+l];
            }
            vals[j/4]=a;
#pragma unroll
            for(int l=0;l<4;l++) {
                float v=reinterpret_cast<float*>(&a)[l];
                if(i+j+l<n && nano_index::key(v)>=limit)mask|=1u<<(j+l);
            }
        }
        int count=__popc(mask),old=size,prior=exclusive(count,w.sums);
        int start=old+prior;
#pragma unroll
        for(int k=0;k<V;k++) {
            if(mask&(1u<<k)) {
                if(start<CAP) {
                    buf[start]=reinterpret_cast<float*>(vals)[k];
                    ids[start]=i+k;
                }
                ++start;
            }
        }
        if(t==T-1)size=old+prior+count;
        __syncthreads();
        if(size>CAP)break;
    }
    int m=size;
    bool ok=m>=TOP&&m<=CAP;
    if(!t) {
        if(stats)stats[blockIdx.x]=m;
        w.bits=0;w.need=TOP;w.start=0;
    }
    __syncthreads();
    const float *row=ok?buf:scores;
    int length=ok?m:n;
    step<20,12,false>(row,length,w);
    step<10,10,false>(row,length,w);
    step<0,10,false>(row,length,w);
    emit<8>(row,length,out,w);
    __syncthreads();
    if(ok)for(int j=t;j<TOP;j+=T)out[j]=ids[out[j]];
}
}
extern "C" int compact_select(int mode,int rows,int first,int stride,const float* scores,int* out,int* stats,cudaStream_t s) {
    if(stride%4||first<8192)return -1;
#define RUN(V,G,S) wide_radix::compact<V,G,S><<<rows,512,0,s>>>(scores,stride,first,out,stats)
    switch(mode) {
        case 0:RUN(8,4,16384);break;
        case 1:RUN(8,4,32768);break;
        case 2:RUN(8,8,32768);break;
        case 3:RUN(16,8,32768);break;
        default:return -1;
    }
    return int(cudaGetLastError());
}
