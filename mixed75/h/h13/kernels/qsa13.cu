// H11 #8: one warp per completed block computes up to two new blocks in parallel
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
template<bool SHARD,int W,bool REG,bool QBUF,bool KBUF,bool SPEC>
__global__ void score11(const half* q,const half* k,const int* table,const int* vis,float* out,
                        const half* keys,const int* base_ptr,const int* tree,
                        int stride,int qr,int qh,int kb,int page,int rank,int order){
    // base is nonnegative, bounded by 546816. Valid for little endian CUDA int32/int64.
    const int warp=threadIdx.x/32;
    const int base=base_ptr[0], past=base/4, lane=threadIdx.x%32;
    if constexpr(SPEC)page=576;
    if(blockIdx.x<2) { if(warp)return;
        // Triton on SM75 emits a sequential FP32 fma.rn chain for these
        // eight keys. Do not use tensor cores here: their accumulation
        // differs in the low bits from the historical-key path below.
        const int col=past+int(blockIdx.x),row=lane>>2,h=lane&3;
        if(SHARD && ((col/page)&1)!=rank)return;
        const int end=4*col+3-base;
        const int ancestor=tree[16*row+end];
        const bool active=(end<=tree[16*row+9] && col<vis[row] && unsigned(ancestor)<8);
        const half* x=keys+(active?ancestor:0)*128;
        const half* y=q+row*qr+h*qh;
        float z=0.f;
        #pragma unroll 4
        for(int i=0;i<128;i+=8){
            uint4 u=*reinterpret_cast<const uint4*>(x+i);
            uint4 v=*reinterpret_cast<const uint4*>(y+i);
            #pragma unroll
            for(int j=0;j<8;j++)
                z=__fmaf_rn(__half2float(reinterpret_cast<half*>(&u)[j]),
                            __half2float(reinterpret_cast<half*>(&v)[j]),z);
        }
        z=fmaxf(z,0.f);
        float4 dots=make_float4(z,__shfl_sync(0xffffffff,z,1,4),
            __shfl_sync(0xffffffff,z,2,4),__shfl_sync(0xffffffff,z,3,4));
        const int idx=SHARD?(col/(page*2)*page+col%page):col;
        if(!h && active && idx<stride)out[row*stride+idx]=reduce11(dots,order);
        return;
    }
    const int i0=16*((int(blockIdx.x)-2)*W+warp);
    if((i0-16*warp)>=stride || (i0-16*warp)>=past)return;
    __shared__ __align__(32) half qs[QBUF?32*136:1];
    if constexpr(QBUF){
        for(int u=threadIdx.x;u<32*16;u+=W*32)
            *reinterpret_cast<uint4*>(qs+(u/16)*136+8*(u%16))=*reinterpret_cast<const uint4*>(q+(u/16)*qh+8*(u%16));
        __syncthreads();q=qs;qh=136;qr=4*qh;
    }
    const int first=SHARD?((i0/page*2+rank)*page+i0%page):i0;
    __shared__ __align__(32) unsigned char storage[(KBUF?16*136*2:REG?32:16*40*4)*W];
    if(i0>=stride || first>=past)return;
    const half* a=k+(int64_t)table[first/page]*kb+(first%page)*128;
    if constexpr(KBUF) {
        half* buf=reinterpret_cast<half*>(storage)+16*136*warp;
        #pragma unroll
        for(int z=lane;z<16*16;z+=32)
            *reinterpret_cast<uint4*>(buf+(z/16)*136+(z%16)*8)=*reinterpret_cast<const uint4*>(a+8*z);
        __syncwarp();a=buf;
    }
    wm::fragment<wm::accumulator,16,16,16,float> acc[2];
    wm::fill_fragment(acc[0],0.f);
    wm::fill_fragment(acc[1],0.f);
    #pragma unroll
    for(int i=0;i<128;i+=16){
        wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> x;
        wm::load_matrix_sync(x,a+i,KBUF?136:128);
        #pragma unroll
        for(int j=0;j<2;j++){
            wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;
            wm::load_matrix_sync(b,q+j*4*qr+i,qh);
            wm::mma_sync(acc[j],x,b,acc[j]);
        }
    }
    if constexpr(REG){
        const int row=(lane/4)+(lane%2)*8;
        #pragma unroll
        for(int col=0;col<4;col++){
            int idx=4*(col%2);
            auto &accum=acc[col/2];
            float aa=fmaxf(accum.x[idx],0.f)+fmaxf(accum.x[idx+1],0.f);
            float bb=fmaxf(accum.x[idx+2],0.f)+fmaxf(accum.x[idx+3],0.f);
            float sum=((lane%2)?bb:aa)+__shfl_xor_sync(0xffffffff,(lane%2)?aa:bb,1);
            if(first+row<past)out[(col*2+(lane%4)/2)*stride+i0+row]=sum;
        }
        return;
    }
    __syncwarp();
    auto *y=reinterpret_cast<float*>(storage)+16*40*warp;
    #pragma unroll
    for(int j=0;j<2;j++)wm::store_matrix_sync(y+j*16,acc[j],40,wm::mem_row_major);
    __syncwarp();
    {
        const int r=lane&15;
        if(first+r>=past)return;
        #pragma unroll
        for(int u=0;u<4;u++){
            const int c=2*u+(lane>>4);
            out[c*stride+i0+r]=reduce11(*reinterpret_cast<float4*>(y+r*40+c*4),0);
        }
    }
}

extern "C" int run12(const half* q,const half* k,const int* t,const int* v,float* z,const half* keys,
                    const int* pos,const int* tree,int width,int qr,int qh,int kb,int page,int rank,int order,int id,cudaStream_t st) {
    if(page!=576 || width%16 || qr!=4*qh || qh%8 || kb%8 || rank < -1 || rank>1 || order!=0)return -1;
    switch(id){
case 0: if(rank==-1)score11<false,1,0,0,0,0><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,0,0,0,0><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 1: if(rank==-1)score11<false,1,0,0,0,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,0,0,0,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 2: if(rank==-1)score11<false,1,1,0,0,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,1,0,0,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 3: if(rank==-1)score11<false,1,1,1,0,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,1,1,0,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 4: if(rank==-1)score11<false,1,1,0,1,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,1,0,1,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 5: if(rank==-1)score11<false,1,1,1,1,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,1,1,1,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 6: if(rank==-1)score11<false,1,0,1,1,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,1,0,1,1,1><<<((width+15)/16)+2,32,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 7: if(rank==-1)score11<false,2,0,0,0,0><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,0,0,0,0><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 8: if(rank==-1)score11<false,2,0,0,0,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,0,0,0,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 9: if(rank==-1)score11<false,2,1,0,0,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,1,0,0,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 10: if(rank==-1)score11<false,2,1,1,0,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,1,1,0,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 11: if(rank==-1)score11<false,2,1,0,1,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,1,0,1,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 12: if(rank==-1)score11<false,2,1,1,1,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,1,1,1,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 13: if(rank==-1)score11<false,2,0,1,1,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,2,0,1,1,1><<<((width+31)/32)+2,64,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 14: if(rank==-1)score11<false,4,0,0,0,0><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,0,0,0,0><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 15: if(rank==-1)score11<false,4,0,0,0,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,0,0,0,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 16: if(rank==-1)score11<false,4,1,0,0,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,1,0,0,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 17: if(rank==-1)score11<false,4,1,1,0,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,1,1,0,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 18: if(rank==-1)score11<false,4,1,0,1,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,1,0,1,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 19: if(rank==-1)score11<false,4,1,1,1,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,1,1,1,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 20: if(rank==-1)score11<false,4,0,1,1,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,4,0,1,1,1><<<((width+63)/64)+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 21: if(rank==-1)score11<false,8,0,0,0,0><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,0,0,0,0><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 22: if(rank==-1)score11<false,8,0,0,0,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,0,0,0,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 23: if(rank==-1)score11<false,8,1,0,0,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,1,0,0,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 24: if(rank==-1)score11<false,8,1,1,0,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,1,1,0,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 25: if(rank==-1)score11<false,8,1,0,1,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,1,0,1,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 26: if(rank==-1)score11<false,8,1,1,1,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,1,1,1,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 27: if(rank==-1)score11<false,8,0,1,1,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,8,0,1,1,1><<<((width+127)/128)+2,256,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 28: if(rank==-1)score11<false,5,1,1,1,1><<<((width+79)/80)+2,160,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,5,1,1,1,1><<<((width+79)/80)+2,160,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
case 29: if(rank==-1)score11<false,3,1,1,1,1><<<((width+47)/48)+2,96,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); else score11<true,3,1,1,1,1><<<((width+47)/48)+2,96,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order); break;
default: return -2;} return cudaPeekAtLastError();}
