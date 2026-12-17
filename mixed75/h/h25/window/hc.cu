#include "static15/static15.cu"
D float logistic19(float x){
    float e,r;
    float t=__fmul_rn(x,__uint_as_float(0xbfb8aa3b));
    asm("ex2.approx.f32 %0,%1;":"=f"(e):"f"(t));
    e=__fadd_rn(1.f,e);
    asm("div.full.f32 %0,%1,%2;":"=f"(r):"f"(1.f),"f"(e));
    return r;
}
template<int R,bool VEC,bool EARLY>
__global__ void lower19(const U* __restrict__ X,const U* __restrict__ W,const T* __restrict__ meta,const U*__restrict__ side,H* l,H*j){
 int t=threadIdx.x,lane=t&31,s=t/32,g=lane>>2,u=lane&3,m=blockIdx.x;
 __shared__ H sm[8*8*8];
 F4 f={};
 U ma[8];
 if constexpr(EARLY){
    #pragma unroll
    for(int k=0;k<8;k++)ma[k]=meta[((m/2)*64+s*8+k)*16+8*(m&1)+g];
 }
 #pragma unroll R
 for(int k=0;k<8;k++){
    int tile=(m/2)*64+s*8+k;
    U p[12],a[16],in[16];
    U shift=EARLY?ma[k]:meta[tile*16+8*(m&1)+g];
    getpacket15<true>(W+tile*768+384*(m&1)+4*lane,p);
    if constexpr(VEC){
        #pragma unroll
        for(int q=0;q<4;q++){
            uint4 v=reinterpret_cast<const uint4*>(X)[(s*8+k)*128+q*32+lane];
            in[4*q]=v.x;in[4*q+1]=v.y;in[4*q+2]=v.z;in[4*q+3]=v.w;
        }
    }else{
        #pragma unroll
        for(int q=0;q<16;q++)in[q]=X[g*4096+s*512+k*64+4*q+u];
    }
    restore15<true>(a,p,shift,side,u);
    #pragma unroll
    for(int q=0;q<16;q++)mma(f,in[q],0,a[q]);
 }
 reinterpret_cast<half2*>(sm)[t]=__floats2half2_rn(f.a*.125f,f.b*.125f);
 __syncthreads();
 if(t<64){
    int row=t/8,col=m*8+t%8;
    float sum=0;
    #pragma unroll
    for(int k=0;k<8;k++)sum=__fadd_rn(sum,__half2float(sm[k*64+t]));
    H low=__float2half_rn(sum);
    if(col<256){
        float e=__half2float(low)*.25f;
        l[((col/32)*32+row*4+(col/2)%4)*8+2*((col/8)%4)+col%2]=__float2half_rn(__fmul_rn(e,logistic19(e)));
    }else if(col<260)j[row*4+col-256]=low;
 }
}
template<int R,int NW,bool CG>
__global__ void upper19(const U* __restrict__ X,const U* __restrict__ W,const T* __restrict__ meta,const U* __restrict__ side,const H* __restrict__ xn,H* out){
 int lane=threadIdx.x&31,g=lane>>2,u=lane&3,odd=g>>2,t=2*u+odd;
 int m=blockIdx.x*NW+threadIdx.x/32, c=m*4+(g&3);
 F4 f={};
 #pragma unroll R
 for(int k=0;k<2;k++){
    int tile=m*2+k;
    U a[16],b[16],p[12],q[12],x[16];
    U al=meta[tile*16+g],bl=meta[tile*16+8+g];
    getpacket15<CG>(W+tile*768+4*lane,p);
    getpacket15<CG>(W+tile*768+384+4*lane,q);
    #pragma unroll
    for(int j=0;j<4;j++){
        uint4 v=reinterpret_cast<const uint4*>(X)[(k*4+j)*32+lane];
        x[4*j]=v.x;x[4*j+1]=v.y;x[4*j+2]=v.z;x[4*j+3]=v.w;
    }
    restore15<true>(a,p,al,side,u);restore15<true>(b,q,bl,side,u);
    #pragma unroll
    for(int j=0;j<16;j++)mma(f,a[j],b[j],x[j]);
 }
 float sum=0;
 #pragma unroll
 for(int z=0;z<2;z++){
    H ga=__float2half_rn((z?f.c:f.a)*.125f),gb=__float2half_rn((z?f.d:f.b)*.125f);
    float a=logistic19(__half2float(ga)), b=logistic19(__half2float(gb));
    float other=__shfl_xor_sync(0xffffffff,odd?a:b,16);
    sum=__fmaf_rn(odd?other:a,__half2float(xn[t*8192+(2*z)*2048+c]),sum);
    sum=__fmaf_rn(odd?b:other,__half2float(xn[t*8192+(2*z+1)*2048+c]),sum);
 }
 out[t*2048+c]=__float2half_rn(sum*.25f);
}
extern "C" int hc19(int v,const U*x,const U*w,const T*m,const U*s,H*l,H*j,int n,cudaStream_t st){
 switch(v){
#define DOWN(i,r,vec,pre) case i:lower19<r,vec,pre><<<n/8,256,0,st>>>(x,w,m,s,l,j);break
#define UP(i,r,nw,cg) case i:upper19<r,nw,cg><<<512/nw,32*nw,0,st>>>(x,w,m,s,l,j);break
 DOWN(0,1,0,0);DOWN(1,2,0,0);DOWN(2,1,1,0);DOWN(3,2,1,0);
 DOWN(4,1,0,1);DOWN(5,2,0,1);DOWN(6,1,1,1);DOWN(7,2,1,1);
 UP(10,1,1,1);UP(11,2,1,1);UP(12,1,2,1);UP(13,2,2,1);
 UP(14,1,1,0);UP(15,2,1,0);UP(16,1,2,0);UP(17,2,2,0);
 default:return -1;
 }
 return cudaPeekAtLastError();
}
