// Coarse INT8 Tensor Core index. Only used for DFlash candidate selection.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
constexpr int K=2048,N=24576;
__global__ void quantize11(const half*x,int* packed,float *scales,
                           const int* ids,const int* slots,int* old,int rows){
 int r=slots?slots[blockIdx.x]:blockIdx.x;
 int t=threadIdx.x;
 __shared__ float m[8];
 __shared__ int skip;
 if(t==0)skip=slots&&old[r]==ids[r];
 __syncthreads();
 if(skip)return;
 union {uint4 v; unsigned short bits[8];} val;
 val.v=r<rows?((const uint4*)x)[r*256+t]:make_uint4(0,0,0,0);
 float a[8],high=0.f;
 #pragma unroll
 for(int i=0;i<8;i++){a[i]=__half2float(__ushort_as_half(val.bits[i]));high=fmaxf(high,fabsf(a[i]));}
 for(int i=16;i;i/=2)high=fmaxf(high,__shfl_xor_sync(0xffffffff,high,i));
 if((t&31)==0)m[t/32]=high;
 __syncthreads();
 high=0.f;
 #pragma unroll
 for(int i=0;i<8;i++)high=fmaxf(high,m[i]);
 float deq=high>0.f?high/127.f:1.f;
 if(t==0){
   scales[r]=deq;
   if(old)old[r]=ids[r];
 }
 float inv=1.f/deq;
 int2 b={};
 unsigned char* z=(unsigned char*)&b;
 #pragma unroll
 for(int i=0;i<8;i++)z[i]=(unsigned char)max(-127,min(127,__float2int_rn(a[i]*inv)));
 int off=(r/8)*4096+(t/2)*32+(r%8)*4+(t%2)*2;
 *(int2*)(packed+off)=b;
}
template<int T> __global__ void mm11(const int* __restrict__ x,const int* __restrict__ w,
                                      const float* sx,const float* sw,half* out){
 int lane=threadIdx.x&31;
 int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 int2 acc[T]={};
 #pragma unroll 4
 for(int k=0;k<128;k++){
    int a=x[k*32+lane];
    #pragma unroll
    for(int j=0;j<T;j++){
        int b=w[(warp*T+j)*4096 + k*32+lane];
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(acc[j].x),"+r"(acc[j].y) : "r"(a),"r"(b));
    }
 }
 int row=lane/4;
 if(row<7){
    #pragma unroll
    for(int j=0;j<T;j++){
        int col=(warp*T+j)*8+(lane&3)*2;
        float2 s=*(const float2*)(sw+col);
        *(half2*)(out+row*N+col)=__floats2half2_rn(float(acc[j].x)*sx[row]*s.x,float(acc[j].y)*sx[row]*s.y);
    }
 }
}
extern "C" int pack11(const half*x,int* packed,float* scales,const int*ids,const int*slots,int*old,cudaStream_t q) {
 quantize11<<<slots?512:N,256,0,q>>>(x,packed,scales,ids,slots,old,N);
 return cudaGetLastError();
}
extern "C" int dot11(const half*x,int*ax,float*sx,const int*w,const float*sw,half*y,int tile,cudaStream_t q) {
 quantize11<<<8,256,0,q>>>(x,ax,sx,nullptr,nullptr,nullptr,7);
 #define GO(t) case t:mm11<t><<<N/32/t,128,0,q>>>(ax,w,sx,sw,y);break;
 switch(tile){GO(1) GO(2) GO(4) GO(8) default:return cudaErrorInvalidValue;}
 return cudaGetLastError();
}

