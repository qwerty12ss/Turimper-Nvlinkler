// H12 / reversible P13 storage for the SM75 DFlash2 BF16->FP16 draft and head.
// A packet contains 16 adjacent m16n8k8 HMMA fragments of one output channel.
// Three low padding bits in each BF16-derived FP16 store the last three fragments.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
using U=unsigned;
using H=__half;
#define D __device__ __forceinline__
constexpr U KEEP=0xfff8fff8, TRIPLE=0x00070007, SIGN=0x80008000;
union Pack2 { __half2 h; U u; };
D U scale(U a,float factor){
    Pack2 x;
    x.u=a;
    x.h=__hmul2(x.h,__float2half2_rn(factor));
    return x.u;
}
D void put_missing(U (&p)[13],U(&r)[16]) {
    #pragma unroll
    for(int i=0;i<13;i++)p[i]=r[i]&KEEP;
    #pragma unroll
    for(int i=0;i<3;i++){
        U z=r[13+i];
        #pragma unroll
        for(int j=0;j<4;j++)p[i*4+j]|=(z>>(3*j+3)) & TRIPLE;
        p[12]|=(z&SIGN)>>(15-i);
    }
}
template<int I> D U missing(const U (&p)[13]){
    if constexpr(I<13)return p[I]&KEEP;
    else {
        constexpr int k=I-13;
        U z=(p[12]<<(15-k))&SIGN;
        #pragma unroll
        for(int j=0;j<4;j++)z|=(p[4*k+j]&TRIPLE)<<(3*j+3);
        return z;
    }
}
D void restore(const U(&p)[13],U(&r)[16]){
    #pragma unroll
    for(int i=0;i<13;i++)r[i]=p[i]&KEEP;
    r[13]=missing<13>(p);r[14]=missing<14>(p);r[15]=missing<15>(p);
}
// Packed storage in [N/16,K/128,2,13*32]. A single row is independently replaceable.
D int at(int m,int k128,int k,int lane){return ((m*(k/128)+k128)*2)*13*32+lane;}
D int loc(int pi,int lane,int i) {
    return i==12? pi+384 : pi+3*lane+(i/4)*128+(i%4);
}
D uint4 readv(const U *p){
    uint4 a;
    asm("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"l"(p));
    return a;
}
template<bool UNPACK>
__global__ void codec(const U *__restrict__ from,U *__restrict__ to,int n,int k,U *__restrict__ invalid){
    int base=blockIdx.x,L=threadIdx.x&31;
    int m=base/(k/128),kg=base%(k/128),b=threadIdx.x/32;
    int row=m*16+b*8+L/4;
    if(n==8192 && k==256) row=((row/4)%4)*2048+(row/16)*4+(row%4);
    int wi=(row*k+kg*128)/2+(L&3);
    int pi=at(m,kg,k,L)+b*13*32;
    U p[13],r[16];
    if constexpr(UNPACK){
        #pragma unroll
        for(int i=0;i<13;i++)p[i]=from[loc(pi,L,i)];
        restore(p,r);
        #pragma unroll
        for(int i=0;i<16;i++)to[wi+4*i]=scale(r[i],0.125f);
    }else{
        U bad=0;
        #pragma unroll
        for(int i=0;i<16;i++){
            U val=from[wi+4*i];
            r[i]=scale(val,8.f);
            bad|=(r[i]&TRIPLE)|(scale(r[i],0.125f)^val);
        }
        if(bad)atomicAdd(invalid,1u);
        put_missing(p,r);
        #pragma unroll
        for(int i=0;i<13;i++)to[loc(pi,L,i)]=p[i];
    }
}
struct F4 {float a,b,c,d;};
D void mma(F4 &r, U a, U b, U c) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(r.a),"+f"(r.b),"+f"(r.c),"+f"(r.d) : "r"(a),"r"(b),"r"(c));
}
template<bool LATE>
D void emit(H *Y,int n,int t,int c,int rows,F4 z) {
    constexpr float s=LATE?0.125f:1.0f;
    Y[t*n+c]=__float2half_rn(z.a*s);
    Y[t*n+c+8]=__float2half_rn(z.c*s);
    if(t+1<rows){
        Y[(t+1)*n+c]=__float2half_rn(z.b*s);
        Y[(t+1)*n+c+8]=__float2half_rn(z.d*s);
    }
}
D U read_cg(const U *p){
    U a;
    asm("ld.global.cg.u32 %0,[%1];":"=r"(a):"l"(p));
    return a;
}
template<bool LATE, bool CG,int WARPS>
__global__ void hm13(const U *__restrict__ X,const U *__restrict__ W,
                     H *__restrict__ Y,int n,int k,int rows){
    int lane=threadIdx.x&31;
    int u=lane&3,g=lane>>2;
    int m=blockIdx.x*WARPS+threadIdx.x/32;
    F4 r={0,0,0,0};
    #pragma unroll 1
    for(int t=0;t<k/128;t++){
        int wi=at(m,t,k,lane);
        U p[13],q[13],a[16],b[16],x[16];
        #pragma unroll
        for(int j=0;j<3;j++){
            const U *h=W+loc(wi,lane,j*4);
            uint4 lo=CG?readv(h):*reinterpret_cast<const uint4*>(h);
            uint4 hi=CG?readv(h+416):*reinterpret_cast<const uint4*>(h+416);
            p[4*j]=lo.x;p[4*j+1]=lo.y;p[4*j+2]=lo.z;p[4*j+3]=lo.w;
            q[4*j]=hi.x;q[4*j+1]=hi.y;q[4*j+2]=hi.z;q[4*j+3]=hi.w;
        }
        p[12]=CG?read_cg(W+wi+384):W[wi+384];
        q[12]=CG?read_cg(W+wi+384+416):W[wi+384+416];
        #pragma unroll
        for(int j=0;j<16;j++)x[j]=X[(min(g,rows-1)*k+t*128)/2+4*j+u];
        restore(p,a);restore(q,b);
        #pragma unroll
        for(int j=0;j<16;j++){
            U v=LATE?a[j]:scale(a[j],.125f);
            U w=LATE?b[j]:scale(b[j],.125f);
            mma(r,v,w,x[j]);
        }
    }
    emit<LATE>(Y,n,2*u,m*16+g,rows,r);
}
extern "C" int p13codec(int unpack,const U *from,U *to,int n,int k,U *invalid,cudaStream_t stream){
    if(n%16||k%128)return -1;
    if(unpack)codec<true><<<n/16*(k/128),64,0,stream>>>(from,to,n,k,invalid);
    else codec<false><<<n/16*(k/128),64,0,stream>>>(from,to,n,k,invalid);
    return cudaGetLastError();
}
extern "C" int p13(int id,const U *X,const U *W,H *Y,int n,int k,int rows,cudaStream_t stream){
    if(n%32||k%128||rows<7||rows>8)return -1;
#define RUN(i,a,b,c) case i:hm13<a,b,c><<<n/(16*c),32*c,0,stream>>>(X,W,Y,n,k,rows);break;
    switch(id){
        RUN(0,false,false,1)
        RUN(1,false,true,1)
        RUN(2,true,false,1)
        RUN(3,true,true,1)
        RUN(4,false,false,2)
        RUN(5,false,true,2)
        RUN(6,true,false,2)
        RUN(7,true,true,2)
        default:return -1;
    }
    return cudaGetLastError();
}
