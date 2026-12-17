// Bit-exact NVFP4 scale decoder, 4 output bytes per lane.
// Pairs of the 16-bit bucket origin and 8-bit local offset cover a 32-byte group.
#include <cuda_runtime.h>
#include <stdint.h>
struct alignas(16) Task{int first,local4;unsigned lo,hi;};
using B=unsigned char;
using U=unsigned;
template<int N> __device__ __forceinline__ void expand(const B* __restrict__ data, B* __restrict__ dst,int e,int tile){
    uint2 entry = reinterpret_cast<const uint2*>(data)[e*2+(N==32768)];
    const B* vals=data+entry.x;
    const B* origin=vals+N/2;
    const B* delta=origin+N/128;
    const B* literals=delta+N/32;
    int pos=tile*1024+threadIdx.x*4;
    U x=reinterpret_cast<const unsigned short*>(vals)[pos/4];
    U y=(x|(x<<8))&0x00ff00ffu;
    U z=(y&0x000f000fu)|((y<<4)&0x0f000f00u);
    U mask=__vcmpeq4(z,0x0f0f0f0fu);
    U flags=__ballot_sync(0xffffffffu,mask!=0);
    U out=(z&~mask)+entry.y*0x01010101u;
    if(flags){
        U n=__popc(mask)>>3;
        U prefix=n;
        #pragma unroll
        for(int step=1;step<=4;step*=2){
            U before=__shfl_up_sync(0xffffffffu,prefix,step,8);
            if((threadIdx.x&7)>=step) prefix+=before;
        }
        if(mask){
            U first=reinterpret_cast<const unsigned short*>(origin)[pos>>8]+delta[pos>>5]+prefix-n;
            #pragma unroll
            for(int j=0;j<4;j++) if(mask&(255u<<(j*8))){
                out=(out&~(255u<<(j*8))) | (U(literals[first++])<<(j*8));
            }
        }
    }
    reinterpret_cast<U*>(dst+e*N)[pos/4]=out;
}
template<bool active> __global__ void unpack(const B* __restrict__ data,B* s1,B* s2,int n,const Task* __restrict__ tasks,const int* count){
    int e=blockIdx.y;
    if(active){
        if(e>=*count)return;
        e=tasks[e].local4;
        if(e<0 || e>=n)return;
    }
    if(blockIdx.x<64)expand<65536>(data,s1,e,blockIdx.x);
    else expand<32768>(data,s2,e,blockIdx.x-64);
}
extern "C" int load_scales(const B* data,B* s1,B* s2,int n,const Task* plan,const int* count,cudaStream_t stream){
    if(n<=0||n>256)return -1;
    if(!plan)unpack<false><<<dim3(96,n),256,0,stream>>>(data,s1,s2,n,nullptr,nullptr);
    else unpack<true><<<dim3(96,64),256,0,stream>>>(data,s1,s2,n,plan,count);
    return cudaPeekAtLastError();
}
