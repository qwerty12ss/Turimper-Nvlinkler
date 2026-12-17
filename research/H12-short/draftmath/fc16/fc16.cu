// FC ReplicatedLinear split by output feature only. Retain all K=10240
// products and the P13 output scaling. For dual inputs, both source ranks
// use the identical local weight block before either partial output is exchanged.
#include "../lane14/lane14.cu"
template<bool CG,int WARPS,bool WIDE,int ROWS,int STEP>
__global__ void fc16_projection(const U *__restrict__ X,const U *__restrict__ W,
                                H *__restrict__ Y){
    int lane=threadIdx.x&31;
    const int u=lane&3,g=lane>>2;
    const int m=blockIdx.x*WARPS+threadIdx.x/32;
    constexpr int n=1024,k=10240;
    static_assert(ROWS==8||ROWS==16);
    F4 r={0,0,0,0},s={0,0,0,0};
    #pragma unroll 1
    for(int t=0;t<80;t+=STEP){
        U a[STEP][16],b[STEP][16],x[STEP][16],z[STEP][16];
        #pragma unroll
        for(int p=0;p<STEP;p++){
            int b0=WIDE?m:(m>>1);
            int wi=at(b0,t+p,k,lane)+(WIDE?0:(m&1)*416);
            packet<CG>(W,wi,lane,a[p]);
            if constexpr(WIDE)packet<CG>(W,wi+416,lane,b[p]);
            #pragma unroll
            for(int j=0;j<16;j++){
                int offset=(g*k+(t+p)*128)/2+4*j+u;
                x[p][j]=X[offset];
                if constexpr(ROWS==16)z[p][j]=X[offset+4*k];
                else z[p][j]=0u;
            }
        }
        #pragma unroll
        for(int p=0;p<STEP;p++){
            #pragma unroll
            for(int j=0;j<16;j++){
                if constexpr(WIDE){
                    mma(r,a[p][j],b[p][j],x[p][j]);
                    if constexpr(ROWS==16)mma(s,a[p][j],b[p][j],z[p][j]);
                }else mma(r,x[p][j],z[p][j],a[p][j]);
            }
        }
    }
    if constexpr(WIDE){
        emit<true>(Y,n,2*u,m*16+g,ROWS,r);
        if constexpr(ROWS==16)emit<true>(Y,n,2*u+8,m*16+g,ROWS,s);
    }else{
        *reinterpret_cast<__half2*>(Y+g*n+8*m+2*u)=__floats2half2_rn(r.a*.125f,r.b*.125f);
        if constexpr(ROWS==16)
            *reinterpret_cast<__half2*>(Y+(g+8)*n+8*m+2*u)=__floats2half2_rn(r.c*.125f,r.d*.125f);
    }
}
extern "C" int fc_projection(int variant,int rows,const U* x,const U* w,H* y,cudaStream_t stream){
    if(rows!=8&&rows!=16)return -1;
#define G16(I,C,R,B,S,N) case I:fc16_projection<C,R,B,N,S><<<1024/((B?16:8)*R),32*R,0,stream>>>(x,w,y);break;
#define B16(I,B,S,N) \
       G16(I+0,false,1,B,S,N) \
       G16(I+1,true,1,B,S,N) \
       G16(I+2,false,2,B,S,N) \
       G16(I+3,true,2,B,S,N)
#define C16(N) switch(variant){B16(0,false,1,N) B16(4,false,2,N) B16(8,true,1,N) default:return -1;}
    if(rows==16)C16(16)
    else C16(8)
    return cudaPeekAtLastError();
}
