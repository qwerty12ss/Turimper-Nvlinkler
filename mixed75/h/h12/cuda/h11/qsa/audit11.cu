// Separate diagnostics. Not launched during standard speed runs.
#include <cuda_runtime.h>
#include <stdint.h>
struct alignas(16) Meta {float th; uint32_t count,bad,retry;};
__global__ void audit11(const Meta* m,int n,unsigned long long* totals){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    bool shortfall=i<n && m[i].count<512;
    bool extra=i<n && m[i].count>2048;
    bool bad=i<n && m[i].bad;
    unsigned mask=__ballot_sync(0xffffffff,shortfall||extra||bad);
    unsigned u=__ballot_sync(0xffffffff,shortfall);
    unsigned o=__ballot_sync(0xffffffff,extra);
    unsigned b=__ballot_sync(0xffffffff,bad);
    if(!(i&31)){
        if(u)atomicAdd(totals+1,(unsigned long long)__popc(u));
        if(o)atomicAdd(totals+2,(unsigned long long)__popc(o));
        if(b)atomicAdd(totals+3,(unsigned long long)__popc(b));
        if(mask)atomicAdd(totals+4,16ULL*((!!(mask&65535))+(!!(mask>>16))));
    }
    if(!i){atomicAdd(totals,(unsigned long long)n); atomicAdd(totals+5,(unsigned long long)((m[0].retry+15)&~15));}
}
extern "C" int measure11(const Meta* m,int n,unsigned long long* out,cudaStream_t stream){
    audit11<<<(n+255)/256,256,0,stream>>>(m,n,out);
    return cudaPeekAtLastError();
}
