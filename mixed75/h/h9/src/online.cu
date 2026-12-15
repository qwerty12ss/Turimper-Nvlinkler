#include <cuda_runtime.h>
// One 4096-byte row per local ID. Only the verified path enters this kernel.
__global__ void renew(const int* tokens,const int* count,int base,
    const uint4* __restrict__ wide,uint4* __restrict__ compact,int* map,
    const int* slots,unsigned char* active,int* cursor) {
    __shared__ int src[8],dst[8],num;
    int ix=threadIdx.x;
    if(ix==0) {
        int n=0,c=*cursor;
        for(int i=0;i<*count && i<8;i++){
            int t=tokens[i]-base;
            if(t<(base?23296:0) || t>=(base?124160:98304) || active[t])continue;
            int k=slots[c++ & 511];
            active[map[k]]=0;
            active[t]=1;
            map[k]=t;
            src[n]=t;dst[n++]=k;
        }
        *cursor=c;
        num=n;
    }
    __syncthreads();
    for(int j=0;j<num;j++)
        compact[dst[j]*256+ix]=wide[src[j]*256+ix];
}
extern "C" int online7(const int *tokens,const int *count,int base,const uint4 *weights,
    uint4 *compact,int *map,const int *slots,unsigned char *active,int *cursor,cudaStream_t st) {
    renew<<<1,256,0,st>>>(tokens,count,base,weights,compact,map,slots,active,cursor);
    return cudaPeekAtLastError();
}
