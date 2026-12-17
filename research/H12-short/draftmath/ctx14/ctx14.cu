// Exact DFlash2 context K/V in one direct-write kernel.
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
struct Context {
 const H *x,*w,*table;
 const int64_t *positions;
 const void *slots[5];
 H *cache[5];
 int rows,pitch;
};
template<int R,bool MAJOR,typename I>
__global__ void store(const __grid_constant__ Context a){
    int lane=threadIdx.x&15;
    int row=blockIdx.x*R+(threadIdx.x>>4);
    int r=min(row,a.rows*5-1);
    int layer=MAJOR?r/a.rows:r%5;
    int token=MAJOR?r%a.rows:r/5;
    int64_t slot=-1;
    const I *ids=static_cast<const I*>(a.slots[layer]);
    if(ids)slot=ids[token];
    const H *src=a.x+(token*5+layer)*256;
    const H *weight=a.w+layer*128;
    const uint4 v=reinterpret_cast<const uint4*>(src)[lane];
    const uint4 payload=reinterpret_cast<const uint4*>(src+128)[lane];
    const uint4 w=reinterpret_cast<const uint4*>(weight)[lane];
    unsigned long long p=a.positions[token];
    const uint4 c=reinterpret_cast<const uint4*>(a.table+p*128)[lane&7];
    const uint4 s=reinterpret_cast<const uint4*>(a.table+p*128+64)[lane&7];
    float acc=0.f;
    #pragma unroll
    for(int j=0;j<8;j++){
       float x=pick(v,j);
       acc=__fmaf_rn(x,x,acc);
    }
    #pragma unroll
    for(int i=0;i<4;i++)acc=__fadd_rn(acc,__shfl_xor_sync(0xffffffffu,acc,1<<i));
    float inv=rsqrtf(__fmaf_rn(acc,1.f/128.f,1.e-6f));
    float result[8];
    #pragma unroll
    for(int i=0;i<8;i+=2){
        float x0=scale(pick(v,i),inv,pick(w,i));
        float x1=scale(pick(v,i+1),inv,pick(w,i+1));
        unsigned opp=__shfl_xor_sync(0xffffffffu,pair(x0,x1),8);
        float y0=__half2float(__ushort_as_half((unsigned short)opp));
        float y1=__half2float(__ushort_as_half(opp>>16));
        result[i]=__fmaf_rn(x0,pick(c,i),__fmul_rn(lane<8?-y0:y0,pick(s,i)));
        result[i+1]=__fmaf_rn(x1,pick(c,i+1),__fmul_rn(lane<8?-y1:y1,pick(s,i+1)));
    }
    if(row<a.rows*5 && slot>=0){
        auto index=(unsigned)slot;
        uint4 *dst=reinterpret_cast<uint4*>(a.cache[layer]+
                         (int64_t)(index/2304)*a.pitch+(index%2304)*256);
        dst[lane]=put(result);
        dst[lane+16]=payload;
    }
}
extern "C" int ctx14(int mode,const H *x,const H *w,const H *table,const int64_t *positions,
                     const void *const *slots,H *const *cache,int rows,int pitch,int bytes,cudaStream_t stream){
    if(rows<1||rows>8||pitch<2304*256||pitch%8||(bytes!=4&&bytes!=8))return -1;
    Context a={};
    a.rows=rows;a.pitch=pitch;a.x=x;a.w=w;a.table=table;a.positions=positions;
    for(int j=0;j<5;j++){a.slots[j]=slots[j];a.cache[j]=cache[j];}
#define RUN(i,r,m) case i: if(bytes==8)store<r,m,int64_t><<<(5*rows+r-1)/r,r*16,0,stream>>>(a);else store<r,m,int32_t><<<(5*rows+r-1)/r,r*16,0,stream>>>(a);break;
    switch(mode){
        RUN(0,2,false)
        RUN(1,4,false)
        RUN(2,8,false)
        RUN(3,2,true)
        RUN(4,4,true)
        RUN(5,8,true)
        default:return -1;
    }
    return (int)cudaPeekAtLastError();
}
