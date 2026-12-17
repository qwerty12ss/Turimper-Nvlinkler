// Role-split m16n8k8 HMMA for low-row SM75 projections. Reuse the exact P13 layout.
#include "../p13/p13.cu"
D U divide256(U pair){
    return scale(pair,.00390625f);
}
template<bool CG>
D void packet(const U *W,int wi,int lane,U (&a)[16]){
    U p[13];
    #pragma unroll
    for(int j=0;j<3;j++){
        const U *h=W+loc(wi,lane,j*4);
        uint4 w=CG?readv(h):*reinterpret_cast<const uint4*>(h);
        p[4*j]=w.x;p[4*j+1]=w.y;p[4*j+2]=w.z;p[4*j+3]=w.w;
    }
    p[12]=CG?read_cg(W+wi+384):W[wi+384];
    restore(p,a);
}
template<bool LATE,bool CG,int WARPS,bool DIV,int PAIR>
__global__ void lane8(const U *__restrict__ X,const U *__restrict__ W,
                      H *__restrict__ Y,int n,int k){
    int lane=threadIdx.x&31;
    int u=lane&3,g=lane>>2;
    int m=blockIdx.x*WARPS+threadIdx.x/32;
    F4 r={0,0,0,0};
    #pragma unroll 1
    for(int t=0;t<k/128;t+=PAIR){
        U b[PAIR][16],x[PAIR][16];
        #pragma unroll
        for(int p=0;p<PAIR;p++){
            int wi=at(m>>1,t+p,k,lane)+(m&1)*416;
            packet<CG>(W,wi,lane,b[p]);
            #pragma unroll
            for(int j=0;j<16;j++)x[p][j]=X[(g*k+(t+p)*128)/2+4*j+u];
        }
        #pragma unroll
        for(int p=0;p<PAIR;p++){
            #pragma unroll
            for(int j=0;j<16;j++){
                U w=LATE?b[p][j]:scale(b[p][j],.125f);
                U a=DIV?divide256(x[p][j]):x[p][j];
                mma(r,a,0u,w);
            }
        }
    }
    constexpr float s=LATE?.125f:1.f;
    *reinterpret_cast<__half2*>(Y+g*n+8*m+2*u)=__floats2half2_rn(r.a*s,r.b*s);
}
// Conventional 16-channel warp with /256 fused into activation loads.
template<bool LATE,bool CG,int WARPS>
__global__ void projected_o(const U *__restrict__ X,const U *__restrict__ W,H *__restrict__ Y){
    constexpr int n=2048,k=1024;
    int lane=threadIdx.x&31;
    int u=lane&3,g=lane>>2;
    int m=blockIdx.x*WARPS+threadIdx.x/32;
    F4 r={0,0,0,0};
    #pragma unroll 1
    for(int t=0;t<k/128;t++){
        int wi=at(m,t,k,lane);
        U a[16],b[16],x[16];
        packet<CG>(W,wi,lane,a);
        packet<CG>(W,wi+416,lane,b);
        #pragma unroll
        for(int j=0;j<16;j++)x[j]=X[(g*k+t*128)/2+4*j+u];
        #pragma unroll
        for(int j=0;j<16;j++){
            U v=LATE?a[j]:scale(a[j],.125f);
            U w=LATE?b[j]:scale(b[j],.125f);
            mma(r,v,w,divide256(x[j]));
        }
    }
    emit<LATE>(Y,n,2*u,m*16+g,8,r);
}
extern "C" int lane14(int id,int div,const U *X,const U *W,H *Y,int n,int k,cudaStream_t stream){
    if(n%32||k%256||(div && (n!=2048||k!=1024)))return -1;
#define RUN(i,a,b,c,p) case i: if(div)lane8<a,b,c,true,p><<<n/(8*c),32*c,0,stream>>>(X,W,Y,n,k);else lane8<a,b,c,false,p><<<n/(8*c),32*c,0,stream>>>(X,W,Y,n,k);break;
#define BATCH(i,c,p) RUN(i,false,false,c,p) RUN(i+1,false,true,c,p) RUN(i+2,true,false,c,p) RUN(i+3,true,true,c,p)
#define ORIG(i,a,b,c) case i: if(!div)return -2;projected_o<a,b,c><<<128/c,32*c,0,stream>>>(X,W,Y);break;
    switch(id){
        BATCH(0,1,1)
        BATCH(4,2,1)
        BATCH(8,1,2)
        BATCH(12,2,2)
        ORIG(16,false,false,1)
        ORIG(17,false,true,1)
        ORIG(18,true,false,1)
        ORIG(19,true,true,1)
        ORIG(20,false,false,2)
        ORIG(21,false,true,2)
        ORIG(22,true,false,2)
        ORIG(23,true,true,2)
        default:return -1;
    }
    return cudaGetLastError();
}
