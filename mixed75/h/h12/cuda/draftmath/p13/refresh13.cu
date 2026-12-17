// Maintain the P13 companion of the 512 editable D7 slots. Same packing as p13.cu.
// One 64-thread block per prospective change. No atomic updates, no launch if R.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
using U=unsigned;
union Pair13 {__half2 h;U u;};
__device__ __forceinline__ U scale13(U a){
    Pair13 z;z.u=a;z.h=__hmul2(z.h,__float2half2_rn(8.f));return z.u;
}
__global__ void recode(const U *__restrict__ from,U *__restrict__ to,const int *__restrict__ slots,
                       const int *__restrict__ ids,int *__restrict__ previous){
    const int s=blockIdx.x;
    __shared__ int changed;
    if(threadIdx.x==0){
        int row=slots[s],id=ids[row];
        changed=previous[s]==id ? -1:row;
        previous[s]=id;
    }
    __syncthreads();
    int row=changed;
    if(row<0)return;
    const int m=row/16, role=row/8%2, kg=threadIdx.x/4,u=threadIdx.x%4;
    int lane=(row%8)*4+u;
    int src=row*1024+kg*64+u, dst=((m*16+kg)*2+role)*416;
    U data[13];
    #pragma unroll
    for(int i=0;i<13;i++)data[i]=scale13(from[src+4*i])&0xfff8fff8;
    #pragma unroll
    for(int i=0;i<3;i++){
        U z=scale13(from[src+4*(13+i)]);
        #pragma unroll
        for(int j=0;j<4;j++)data[4*i+j]|=(z>>(3*j+3))&0x00070007;
        data[12]|=(z&0x80008000)>>(15-i);
    }
    #pragma unroll
    for(int i=0;i<3;i++)*reinterpret_cast<uint4*>(to+dst+i*128+lane*4)=
          make_uint4(data[i*4],data[i*4+1],data[i*4+2],data[i*4+3]);
    to[dst+384+lane]=data[12];
}
extern "C" int refresh13(const U *W,U *P,const int *slots,const int *ids,int *previous,cudaStream_t stream){
    recode<<<512,64,0,stream>>>(W,P,slots,ids,previous);
    return cudaGetLastError();
}
