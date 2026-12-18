#include <cuda_fp16.h>
#include "../../decode/exponents.cuh"
using U=unsigned char;
constexpr int L=768,H=2048,T=10,BYTES=H*L/2;
struct Bank{const U *host,*gpu,*scale;const int *slot;};
struct Route{float x[L],weights[T];int ids[T];};
struct Plan{int jobs,slot[60],ids[60],dest[60];};
__device__ float act(float x){float t=16.f*tanhf(fmaxf(0.f,x)*0.0625f);return t*t;}
__device__ float sum(float v){for(int i=16;i;i/=2)v+=__shfl_xor_sync(0xffffffff,v,i);return v;}
__device__ __forceinline__ void unpack4(unsigned w,float* z){
    unsigned v=(w&0x000f000fu);
    unsigned bits=((v&0x00070007u)<<9)|((v&0x00080008u)<<12);
    float2 pair=__half22float2(*reinterpret_cast<half2*>(&bits));
    z[0]=pair.x*16384.f;
    z[4]=pair.y*16384.f;
}
#include "../../decode/permute.cuh"
__global__ void check(float* result){
    unsigned code=blockIdx.x*256+threadIdx.x;
    expand_bytes(code,result+4*code);
}
extern "C" int check_expand(float* r,cudaStream_t s){
    check<<<256,256,0,s>>>(r);
    return int(cudaGetLastError());
}
extern "C" int test_expert(int mode,int down,int routes,Bank* b,Route* in,float* h,float* out,Plan* plan,cudaStream_t s){
#define GO(D,R,P) panel_expert<D,R,P><<<dim3((D?L:H)/(4*R),routes),128,0,s>>>(*b,in,h,D?out:h,plan,nullptr)
#define PICK(R,P) if(down){GO(true,R,P);}else{GO(false,R,P);}break
    switch(mode){
        case 0:PICK(1,false);
        case 1:PICK(1,true);
        case 2:PICK(2,false);
        case 3:PICK(2,true);
        case 4:PICK(4,false);
        case 5:PICK(4,true);
        default:return -1;
    }
    return int(cudaGetLastError());
}
