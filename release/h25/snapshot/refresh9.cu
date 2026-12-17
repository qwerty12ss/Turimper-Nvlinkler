#include <cuda_runtime.h>
// Single-request serving only. Input IDs are those of the new request. Old
// IDs can include promotions. No source from an earlier request is selected.
__global__ void renew9(const uint4* base, const int* next, int* last, uint4* rows){
    int lane=threadIdx.x&31;
    int row=blockIdx.x*8+(threadIdx.x>>5);
    int src=next[row];
    // Elect a single reader before updating the index in-place.
    int old=__shfl_sync(0xffffffffu,lane?0:last[row],0);
    if(src!=old){
        #pragma unroll
        for(int i=0;i<256;i+=32)rows[row*256+lane+i]=base[src*256+lane+i];
        if(!lane)last[row]=src;
    }
}
extern "C" int refresh9(const uint4* weights,const int* next,int* last,uint4* rows,cudaStream_t st) {
    renew9<<<3072,256,0,st>>>(weights,next,last,rows);
    return cudaGetLastError();
}
