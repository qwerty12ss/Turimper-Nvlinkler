// DFlash2, SM75, TP2, eight inputs, eight Q heads and one K head, d=128.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
using H=__half;
#define D __device__ __forceinline__
D float pick(uint4 v,int j) {
   unsigned a=j<4?(j<2?v.x:v.y):(j<6?v.z:v.w);
   return __half2float(__ushort_as_half((a>>((j&1)*16))&0xffff));
}
D unsigned pair(float x,float y){return (unsigned)__half_as_ushort(__float2half_rn(x))|((unsigned)__half_as_ushort(__float2half_rn(y))<<16);}
D uint4 put(float *x){
   return make_uint4(pair(x[0],x[1]),
                     pair(x[2],x[3]),
                     pair(x[4],x[5]),
                     pair(x[6],x[7]));
}
D float scale(float x,float inv,float w){
    return __half2float(__float2half_rn(__fmul_rn(__fmul_rn(x,inv),w)));
}
template<int R,int REV> __global__ void rope_kernel(
 const H*__restrict__ qkv,const H*__restrict__ qw,const H*__restrict__ kw,
 const H*__restrict__ table,const int64_t*__restrict__ positions,
 H*__restrict__ q,H*__restrict__ k,float eps){
    int lane=threadIdx.x&15;
    int row=blockIdx.x*R+(threadIdx.x>>4);
    int h=row%9,token=row/9;
    if(token>=8)return;
    const H *src=qkv+token*1280+h*128;
    const H *w=h==8?kw:qw;
    const uint4 v=reinterpret_cast<const uint4*>(src)[lane];
    const uint4 a=reinterpret_cast<const uint4*>(w)[lane];
    unsigned long long p=positions[token];
    const uint4 c=reinterpret_cast<const uint4*>(table+p*128)[lane&7];
    const uint4 s=reinterpret_cast<const uint4*>(table+p*128+64)[lane&7];
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
       float x=pick(v,j);
       acc=__fmaf_rn(x,x,acc);
    }
    #pragma unroll
    for(int i=0;i<4;i++)acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffffu,acc,REV?(1<<i):(8>>i)));
    float inv=rsqrtf(__fmaf_rn(acc,1.f/128.f,eps));
    float result[8];
    #pragma unroll
    for(int i=0;i<8;i+=2){
        float x0=scale(pick(v,i),inv,pick(a,i));
        float x1=scale(pick(v,i+1),inv,pick(a,i+1));
        unsigned opp=__shfl_xor_sync(0xffffffffu,pair(x0,x1),8);
        float y0=__half2float(__ushort_as_half((unsigned short)opp));
        float y1=__half2float(__ushort_as_half(opp>>16));
        result[i]=__fmaf_rn(x0,pick(c,i),__fmul_rn(lane<8?-y0:y0,pick(s,i)));
        result[i+1]=__fmaf_rn(x1,pick(c,i+1),__fmul_rn(lane<8?-y1:y1,pick(s,i+1)));
    }
    H *dst=h==8?k+token*128:q+token*1024+h*128;
    reinterpret_cast<uint4*>(dst)[lane]=put(result);
}
extern "C" int rope12(int mode,const H *qkv,const H *qw,const H *kw,const H *table,const int64_t *positions,H *q,H *k,float eps,cudaStream_t stream){
#define RK(R,A) rope_kernel<R,A><<<(72+R-1)/R,R*16,0,stream>>>(qkv,qw,kw,table,positions,q,k,eps)
    switch(mode){
        case 0: RK(2,0);break;
        case 1: RK(4,0);break;
        case 2: RK(8,0);break;
        case 3: RK(2,1);break;
        case 4: RK(4,1);break;
        case 5: RK(8,1);break;
        default:return -1;
    }
    return (int)cudaPeekAtLastError();
}
