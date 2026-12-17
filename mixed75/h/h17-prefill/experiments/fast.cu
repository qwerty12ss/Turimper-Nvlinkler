// SPDX-License-Identifier: MIT
// Packed input produced by H14 on a single full SM75 prefill chunk.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
struct Eight { float x[8]; };
__device__ __forceinline__ Eight convert8(uint4 bits) {
    unsigned words[4]={bits.x,bits.y,bits.z,bits.w};
    Eight result;
    #pragma unroll
    for(int j=0;j<8;j++)
        result.x[j]=__half2float(__ushort_as_half(words[j/2]>>((j%2)*16)));
    return result;
}
template<int W,int T>
__global__ void scan4608(const uint4 *__restrict__ q,const uint4 *__restrict__ k,
                         const half *__restrict__ v,const float *__restrict__ g,
                         const float *__restrict__ b,float *__restrict__ state,
                         half *__restrict__ out,float scale) {
    constexpr int C=W*2;
    const int h=blockIdx.x, tid=threadIdx.x, lane=tid%16;
    const int c=tid/16, first=blockIdx.y*C, col=first+c;
    const int off=(h*128+col)*128+lane;
    q+=(h/2)*16; k+=(h/2)*16;
    float s[8],carry=0.f;
    Eight key=convert8(k[lane]);
    #pragma unroll
    for(int j=0;j<8;j++) {
        s[j]=state[off+16*j];
        carry+=s[j]*key.x[j];
    }
    #pragma unroll
    for(int d=8;d;d/=2)carry+=__shfl_xor_sync(~0u,carry,d,16);

    __shared__ uint4 Q[2*T][16],K[2*T][16];
    __shared__ float V[2*T][C],G[2*T],B[2*T];
    for(int i=0;i<4608;i+=T) {
        // Publish the previous bank, then refill the bank no longer in use.
        __syncthreads();
        for(int p=i==0?0:i+T;p<=i+T && p<4608;p+=T) {
            int dst=p&T;
            #pragma unroll
            for(int u=tid;u<T*16;u+=W*32) {
                int row=u/16;
                Q[dst+row][lane]=q[(p+row)*128+lane];
                K[dst+row][lane]=k[min(p+row+1,4607)*128+lane];
            }
            if(tid<T*C)V[dst+tid/C][tid%C]=__half2float(v[((p+tid/C)*16+h)*128+first+tid%C]);
            if(tid<T) {
                G[dst+tid]=__expf(g[(p+tid)*16+h]);
                B[dst+tid]=b[(p+tid)*16+h];
            }
        }
        if(!i)__syncthreads();
        #pragma unroll 4
        for(int x=0;x<T;x++) {
            int t=(i&T)+x;
            Eight query=convert8(Q[t][lane]),next=convert8(K[t][lane]);
            float gate=G[t],delta=(V[t][c]-gate*carry)*B[t];
            float y=0.f;
            carry=0.f;
            #pragma unroll
            for(int j=0;j<8;j++) {
                s[j]=fmaf(key.x[j],delta,gate*s[j]);
                y+=s[j]*query.x[j];
                carry+=s[j]*next.x[j];
            }
            key=next;
            // Each lane needs the same carry. XOR keeps the original lane-0 tree.
            #pragma unroll
            for(int d=8;d;d/=2) {
                float r=__shfl_down_sync(~0u,y,d,16);
                float f=__shfl_xor_sync(~0u,carry,d,16);
                y+=r; carry+=f;
            }
            if(!lane)out[((i+x)*16+h)*128+col]=__float2half(y*scale);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)state[off+16*j]=s[j];
}
}
extern "C" int run(const uint4 *q,const uint4 *k,const half *v,const float *g,
                   const float *b,float *state,half *out,float scale,cudaStream_t stream,int mode) {
#define RUN(W,T) scan4608<W,T><<<dim3(16,64/W),W*32,0,stream>>>(q,k,v,g,b,state,out,scale)
    switch(mode) {
        case 404: RUN(4,4);break;
        case 408: RUN(4,8);break;
        case 416: RUN(4,16);break;
        case 804: RUN(8,4);break;
        case 808: RUN(8,8);break;
        case 816: RUN(8,16);break;
        default: return -1;
    }
#undef RUN
    return (int)cudaGetLastError();
}
