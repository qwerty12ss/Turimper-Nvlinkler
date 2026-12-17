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
template<int W,int T,int U>
__global__ void scan4608(const uint4 *__restrict__ q,const uint4 *__restrict__ k,
                         const half *__restrict__ v,const float *__restrict__ g,
                         const float *__restrict__ b,float *__restrict__ state,
                         half *__restrict__ out,float scale) {
    constexpr int C=W*4;
    const int h=blockIdx.x, tid=threadIdx.x, lane=tid%16;
    const int c=2*(tid/16), first=blockIdx.y*C, col=first+c;
    const int off=(h*128+col)*128+lane;
    q+=(h/2)*16; k+=(h/2)*16;
    float s[2][8],carry[2]={};
    Eight key=convert8(k[lane]);
    #pragma unroll
    for(int j=0;j<8;j++) {
        #pragma unroll
        for(int p=0;p<2;p++) {
            s[p][j]=state[off+128*p+16*j];
            carry[p]+=s[p][j]*key.x[j];
        }
    }
    #pragma unroll
    for(int d=8;d;d/=2) {
        #pragma unroll
        for(int p=0;p<2;p++)carry[p]+=__shfl_xor_sync(~0u,carry[p],d,16);
    }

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
            #pragma unroll
            for(int u=tid;u<T*C;u+=W*32)
                V[dst+u/C][u%C]=__half2float(v[((p+u/C)*16+h)*128+first+u%C]);
            if(tid<T) {
                G[dst+tid]=__expf(g[(p+tid)*16+h]);
                B[dst+tid]=b[(p+tid)*16+h];
            }
        }
        if(!i)__syncthreads();
        #pragma unroll U
        for(int x=0;x<T;x++) {
            int t=(i&T)+x;
            Eight query=convert8(Q[t][lane]),next=convert8(K[t][lane]);
            float gate=G[t],delta[2],y[2]={};
            #pragma unroll
            for(int p=0;p<2;p++) {
                delta[p]=(V[t][c+p]-gate*carry[p])*B[t];
                carry[p]=0;
            }
            #pragma unroll
            for(int j=0;j<8;j++) {
                #pragma unroll
                for(int p=0;p<2;p++) {
                    s[p][j]=fmaf(key.x[j],delta[p],gate*s[p][j]);
                    y[p]+=s[p][j]*query.x[j];
                    carry[p]+=s[p][j]*next.x[j];
                }
            }
            key=next;
            #pragma unroll
            for(int d=8;d;d/=2) {
                #pragma unroll
                for(int p=0;p<2;p++) {
                    float r=__shfl_down_sync(~0u,y[p],d,16);
                    float f=__shfl_xor_sync(~0u,carry[p],d,16);
                    y[p]+=r; carry[p]+=f;
                }
            }
            if(!lane)*reinterpret_cast<half2*>(out+((i+x)*16+h)*128+col)=__floats2half2_rn(y[0]*scale,y[1]*scale);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        state[off+16*j]=s[0][j];state[off+128+16*j]=s[1][j];
    }
}
}
extern "C" int run(const uint4 *q,const uint4 *k,const half *v,const float *g,
                   const float *b,float *state,half *out,float scale,cudaStream_t stream,int mode) {
#define RUN(W,T,U) scan4608<W,T,U><<<dim3(16,32/W),W*32,0,stream>>>(q,k,v,g,b,state,out,scale)
    switch(mode) {
        case 144: RUN(1,4,4);break;
        case 148: RUN(1,4,8);break;
        case 184: RUN(1,8,4);break;
        case 188: RUN(1,8,8);break;
        case 1164: RUN(1,16,4);break;
        case 1168: RUN(1,16,8);break;
        case 244: RUN(2,4,4);break;
        case 248: RUN(2,4,8);break;
        case 284: RUN(2,8,4);break;
        case 288: RUN(2,8,8);break;
        case 2164: RUN(2,16,4);break;
        case 2168: RUN(2,16,8);break;
        case 444: RUN(4,4,4);break;
        case 448: RUN(4,4,8);break;
        case 484: RUN(4,8,4);break;
        case 488: RUN(4,8,8);break;
        case 4164: RUN(4,16,4);break;
        case 4168: RUN(4,16,8);break;
        default:return -1;
    }
    return cudaGetLastError();
}
