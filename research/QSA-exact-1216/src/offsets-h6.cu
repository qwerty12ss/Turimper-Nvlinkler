#include <cuda_runtime.h>
#include <stdint.h>
struct D {const int64_t *in;int64_t *out;int64_t s0,s1;unsigned page;};
__global__ void three(D a,D b,D c,int* counters){
    unsigned t=threadIdx.x;
    if(counters)counters[t]=0;
    if(t>=24)return;
    const D d=t<8?a:(t<16?b:c);
    unsigned i=t&7;
    int64_t x=d.in[i], result=-1;
    if(x>=0){
        // Capacity checked by caller. Preserve the integer domain for large indices.
        const unsigned p=d.page;
        const int64_t q=(uint64_t(x)<=0xffffffffULL)?(unsigned(x)/p):(x/p);
        result=q*d.s0+(x-q*p)*d.s1;
    }
    d.out[i]=result;
}
extern "C" int prepare24(D a,D b,D c,int* counters,cudaStream_t st) {
    if(!a.page||!b.page||!c.page)return -1;
    three<<<1,32,0,st>>>(a,b,c,counters);
    return int(cudaPeekAtLastError());
}
