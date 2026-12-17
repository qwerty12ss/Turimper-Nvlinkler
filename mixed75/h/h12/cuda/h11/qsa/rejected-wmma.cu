// H11 #8: one special warp computes all newly completed blocks in parallel
// with all history tiles. No other warp ever writes those score columns.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
namespace wm=nvcuda::wmma;
__device__ __forceinline__ float reduce11(float4 f, int order) {
    float a=fmaxf(0.f,f.x), b=fmaxf(0.f,f.y), c=fmaxf(0.f,f.z), d=fmaxf(0.f,f.w);
    if(order==0)return (a+b)+(c+d);
    if(order==1)return (a+c)+(b+d);
    return ((a+b)+c)+d;
}
template<bool SHARD>
__global__ void score11(const half* q,const half* k,const int* table,const int* vis,float* out,
                        const half* keys,const int* base_ptr,const int* tree,
                        int stride,int qr,int qh,int kb,int page,int rank,int order){
    // base is nonnegative, bounded by 546816. Valid for little endian CUDA int32/int64.
    const int base=base_ptr[0], past=base/4, lane=threadIdx.x;
    const bool tail=blockIdx.x==0;
    const int i0=16*(int(blockIdx.x)-1);
    const int first=SHARD?((i0/page*2+rank)*page+i0%page):i0;
    __shared__ __align__(32) unsigned char storage[4096];
    half *tile=reinterpret_cast<half*>(storage);
    const half* a;
    if(tail) {
        #pragma unroll
        for(int i=lane;i<256;i+=32)
            reinterpret_cast<uint4*>(tile)[i]=i<128?reinterpret_cast<const uint4*>(keys)[i]:make_uint4(0,0,0,0);
        __syncwarp();
        a=tile;
    }else{
        if(i0>=stride || first>=past)return;
        a=k+(int64_t)table[first/page]*kb+(first%page)*128;
    }
    wm::fragment<wm::accumulator,16,16,16,float> acc[2];
    wm::fill_fragment(acc[0],0.f);
    wm::fill_fragment(acc[1],0.f);
    #pragma unroll
    for(int i=0;i<128;i+=16){
        wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> x;
        wm::load_matrix_sync(x,a+i,128);
        #pragma unroll
        for(int j=0;j<2;j++){
            wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;
            wm::load_matrix_sync(b,q+j*4*qr+i,qh);
            wm::mma_sync(acc[j],x,b,acc[j]);
        }
    }
    __syncwarp();
    auto *y=reinterpret_cast<float*>(storage);
    #pragma unroll
    for(int j=0;j<2;j++)wm::store_matrix_sync(y+j*16,acc[j],40,wm::mem_row_major);
    __syncwarp();
    if(tail) {
        if(lane>=16)return;
        const int row=lane&7,col=past+(lane>>3);
        if(SHARD && ((col/page)&1)!=rank)return;
        const int end=4*col+3-base;
        if(end>tree[row*16+9] || col>=vis[row])return;
        const int idx=SHARD?(col/(page*2)*page+col%page):col;
        const int ancestor=tree[row*16+end];
        if(idx<stride)out[row*stride+idx]=(unsigned)ancestor<8?
            reduce11(*reinterpret_cast<float4*>(y+ancestor*40+row*4),order):0.f;
    }else{
        const int r=lane&15;
        if(first+r>=past)return;
        #pragma unroll
        for(int u=0;u<4;u++){
            const int c=2*u+(lane>>4);
            out[c*stride+i0+r]=reduce11(*reinterpret_cast<float4*>(y+r*40+c*4),0);
        }
    }
}
extern "C" int run11(const half* q,const half* k,const int* t,const int* v,float* z,const half* keys,
                    const int* pos,const int* tree,int width,int qr,int qh,int kb,int page,int rank,int order,cudaStream_t st) {
    if(page<=0 || page%16 || width%16 || qr!=4*qh || qh%8 || kb%8 || rank < -1 || rank>1 || order<0 || order>2)return -1;
    if(rank<0)score11<false><<<width/16+1,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order);
    else score11<true><<<width/16+1,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order);
    return cudaPeekAtLastError();
}
