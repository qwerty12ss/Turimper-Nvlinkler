// FP16 inputs, FP32 accumulator, 8 query rows. A warp computes a 16x8
// transposed tile. SM75 mma.m16n8k8 reads two 16-bit values per lane.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
template<int K,int WARPS>
__global__ void tiny(const half* __restrict__ x,const half* __restrict__ w,half* __restrict__ y,int n){
 const int lane=threadIdx.x&31, row=lane>>2, pair=(lane&3)*2;
 const int col=(blockIdx.x*WARPS+threadIdx.x/32)*16;
 if(col>=n)return;
 float c0=0,c1=0,c2=0,c3=0;
 const half* a=w+(col+row)*K+pair;
 const half* b=x+row*K+pair;
 #pragma unroll 8
 for(int k=0;k<K;k+=8){
    unsigned a0=*reinterpret_cast<const unsigned*>(a+k);
    unsigned a1=*reinterpret_cast<const unsigned*>(a+k+8*K);
    unsigned b0=*reinterpret_cast<const unsigned*>(b+k);
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
      :"+f"(c0),"+f"(c1),"+f"(c2),"+f"(c3):"r"(a0),"r"(a1),"r"(b0));
 }
 half *out=y+pair*n+col+row;
 out[0]=__float2half_rn(c0);out[n]=__float2half_rn(c1);
 out[8]=__float2half_rn(c2);out[n+8]=__float2half_rn(c3);
}
extern "C" int mm8(const half*x,const half*w,half*y,int n,int k,int warps,cudaStream_t stream){
 if(n%16||n<16)return -1;
 #define RUN(K,W) if(k==K&&warps==W){tiny<K,W><<<(n+16*W-1)/(16*W),32*W,0,stream>>>(x,w,y,n);return cudaPeekAtLastError();}
 #define S(K) RUN(K,1) RUN(K,2) RUN(K,4)
 S(256) S(2048) S(8192)
 return -2;
}
// TP2 Humming K7. Build both GEMMs' block tables in logical expert
// order but emit the physical LRU slot directly; no global 256-bin sort.
// Each CTA contains exactly two warps. Works on duplicate/padded warmup IDs.
__global__ void align64(const int *ids,const int *map,int *sorted,int *expert,int *padded,int off){
 __shared__ int id[64],blocks[64];
 int i=threadIdx.x;
 int e=max(0,min(255,ids[i]));
 id[i]=e;
 #pragma unroll
 for(int j=0;j<8;j++)sorted[i+j*64]=64;
 expert[i]=-1;
 __syncthreads();
 int less=0,total=0;
 #pragma unroll
 for(int j=0;j<64;j++){
   int eq=id[j]==e;
   less+=eq && j<i;total+=eq;
 }
 blocks[i]=less==0?(total+7)/8:0;
 __syncthreads();
 int base=0,n=0;
 #pragma unroll
 for(int j=0;j<64;j++){
    int size=blocks[j];
    if(id[j]<e)base+=size;
    n+=size;
 }
 if(i==0)padded[0]=n*8;
 sorted[base*8+less]=i;
 if(!(less&7))expert[base+less/8]=map[i]+off;
}
extern "C" int route64(const int*ids,const int*map,int*sorted,int*expert,int*padded,int off,cudaStream_t s){
 align64<<<1,64,0,s>>>(ids,map,sorted,expert,padded,off);
 return cudaPeekAtLastError();
}
// Gather local logits and IDs with one TP2 collective. Preserve all bits
// including special tokens and ties. Do not truncate IDs to 16 bits.
template<class V,class I>
__global__ void send_pairs(const V* v,const I* id,int base,int2* packed){
 int i=threadIdx.x;
 if(i<112)packed[i]=make_int2(int(v[i]),int(id[i])+base);
}
template<class V>
__global__ void recv_pairs(const int2 *packed,V *v,int64_t *ids){
 int i=threadIdx.x;
 if(i<224){
  int idx=(i%32>=16?112:0)+(i/32)*16+(i%16);
  int2 p=packed[idx]; v[i]=V(p.x); ids[i]=p.y;
 }
}
extern "C" int send16(void *v,void *ids,int2 *p,int base,int vb,int ib,cudaStream_t s){
 #define SEND(V,I) if(vb==sizeof(V)&&ib==sizeof(I)) {send_pairs<<<1,128,0,s>>>((V*)v,(I*)ids,base,p);return cudaPeekAtLastError();}
 SEND(uint16_t,int32_t) SEND(uint16_t,int64_t) SEND(int,int32_t) SEND(int,int64_t)
 return -1;
}
extern "C" int recv16(const int2*p,void*v,int64_t*ids,int vb,cudaStream_t s){
 if(vb==2)recv_pairs<<<1,224,0,s>>>(p,(uint16_t*)v,ids);
 else recv_pairs<<<1,224,0,s>>>(p,(int*)v,ids);
 return cudaPeekAtLastError();
}
