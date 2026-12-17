#include <math_constants.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct Item { float v; int id; };
static_assert(sizeof(Item)==8);
constexpr unsigned FULL=0xffffffff;
template<class T,class I>
__global__ void send(const T *v,const I *idx,const int *active,int base,Item *out){
    int i=threadIdx.x;
    int pos=i<32?i:32+(i-32)/16*32+(i&15);
    out[i]={float(v[pos]),active[idx[pos]]+base};
}
__device__ __forceinline__ bool better(float x,int i,float y,int j){
    return x>y||(x==y&&i<j);
}
template<int K> __device__ __forceinline__ void merge(const Item *buf,int step,int64_t *ids,float *v){
    int i=threadIdx.x,lane=i%K,off=step?(step+1)*16:0;
    Item a=buf[off+lane],b=buf[128+off+K-1-lane];
    int ix=better(a.v,lane,b.v,2*K-1-lane)?lane:2*K-1-lane;
    Item m=ix<K?a:b;
    #pragma unroll
    for(int q=K/2;q;q/=2){
        float w=__shfl_xor_sync(FULL,m.v,q,K);
        int j=__shfl_xor_sync(FULL,ix,q,K),id=__shfl_xor_sync(FULL,m.id,q,K);
        if(better(w,j,m.v,ix)==((lane&q)==0)){ix=j;m.v=w;m.id=id;}
    }
    if(i<K){
        int pos=(step==0&&i>=16)?7*16+i-16:step*16+i;
        ids[pos]=m.id;v[pos]=m.v;
        if(step==1){ids[128+i]=m.id;v[128+i]=m.v;}
    }
}
__global__ void receive(const Item *buf,int64_t *ids,float *v){
    if(blockIdx.x==0)merge<32>(buf,0,ids,v);
    else merge<16>(buf,blockIdx.x,ids,v);
}
__device__ __forceinline__ int best(float v,int lane){
    int j=lane;
    #pragma unroll
    for(int q=16;q;q/=2){
        float w=__shfl_xor_sync(FULL,v,q);
        int k=__shfl_xor_sync(FULL,j,q);
        if(better(w,k,v,j)){j=k;v=w;}
    }
    return j;
}
__global__ void choose(int64_t *ids,float *v,float *scores){
    int lane=threadIdx.x;
    // Masked lanes use a sentinel index so even -inf ties select valid slots.
    float val=scores[lane<16?lane:7*256+(lane-16)];
    float z=lane>=14?val:-CUDART_INF_F;
    int a=best(z,lane>=14?lane:64);
    int b=best(lane!=a?z:-CUDART_INF_F,lane>=14&&lane!=a?lane:64);
    int k0=min(a,b),k1=max(a,b);
    int ix=lane&1?k1:k0;
    int offset=ix<16?ix:112+ix-16;
    int64_t id=ids[offset];
    float unary=v[offset];
    float edge0=scores[(ix<16?0:7*256)+(lane/2)*16+(ix&15)];
    int j=lane<16?k0:k1;
    float edge1=scores[(j<16?256:8*256)+(j&15)*16+(lane&15)];
    __syncwarp();
    if(lane<2){ids[14+lane]=id;v[14+lane]=unary;}
    scores[(lane/2)*16+14+(lane&1)]=edge0;
    scores[256+14*16+lane]=edge1;
}
extern "C" int pack19(const void *v,const void *idx,const int *active,int base,Item *out,int vs,int is,cudaStream_t s){
    if(vs==2 && is==4)send<<<1,128,0,s>>>((const half*)v,(const int*)idx,active,base,out);
    else if(vs==2 && is==8)send<<<1,128,0,s>>>((const half*)v,(const int64_t*)idx,active,base,out);
    else if(vs==4 && is==4)send<<<1,128,0,s>>>((const float*)v,(const int*)idx,active,base,out);
    else if(vs==4 && is==8)send<<<1,128,0,s>>>((const float*)v,(const int64_t*)idx,active,base,out);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
extern "C" int merge19(const Item *buf,int64_t *ids,float *v,cudaStream_t s){
    receive<<<7,32,0,s>>>(buf,ids,v);
    return cudaGetLastError();
}
extern "C" int choose19(int64_t *ids,float *v,float *scores,cudaStream_t s){
    choose<<<1,32,0,s>>>(ids,v,scores);
    return cudaGetLastError();
}
