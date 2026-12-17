#include "p13/p13.cu"
__global__ void order18(const U* __restrict__ x,U* __restrict__ z){
 int l=threadIdx.x&31,t=blockIdx.x/4,i=blockIdx.x%4;
 int start=(l>>2)*1024+t*64+16*i+(l&3);
 *reinterpret_cast<uint4*>(z+blockIdx.x*128+l*4)=make_uint4(x[start],x[start+4],x[start+8],x[start+12]);
}
template<int B,int R,int WARPS,bool REORDER,bool LATE>
__global__ void mat18(const U* __restrict__ X,const U* __restrict__ W,H* __restrict__ Y,int n){
 int l=threadIdx.x&31,g=l>>2,u=l&3;
 int m=blockIdx.x*WARPS+threadIdx.x/32;
 F4 r={0,0,0,0};
 #pragma unroll R
 for(int t=0;t<16;t++){
    int wi=(((m/(2/B))*16+t)*2+(B==1?(m&1):0))*416+l;
    U p[B][13],a[B][16],x[16];
    #pragma unroll
    for(int b=0;b<B;b++){
      #pragma unroll
      for(int j=0;j<3;j++){
        uint4 v=readv(W+loc(wi+416*b,l,j*4));
        p[b][4*j]=v.x;p[b][4*j+1]=v.y;p[b][4*j+2]=v.z;p[b][4*j+3]=v.w;
      }
      p[b][12]=read_cg(W+wi+416*b+384);
    }
    #pragma unroll
    for(int j=0;j<4;j++){
      if constexpr(REORDER){
        uint4 v=*reinterpret_cast<const uint4*>(X+512*t+128*j+4*l);
        x[4*j]=v.x;x[4*j+1]=v.y;x[4*j+2]=v.z;x[4*j+3]=v.w;
      }else{
        #pragma unroll
        for(int i=0;i<4;i++)x[4*j+i]=X[g*1024+t*64+16*j+4*i+u];
      }
    }
    #pragma unroll
    for(int b=0;b<B;b++)restore(p[b],a[b]);
    #pragma unroll
    for(int j=0;j<16;j++){
       U v=LATE?a[0][j]:scale(a[0][j],.125f);
       if constexpr(B==2)mma(r,v,LATE?a[1][j]:scale(a[1][j],.125f),x[j]);
       else mma(r,x[j],0u,v);
    }
 }
 if constexpr(B==2)emit<LATE>(Y,n,2*u,m*16+g,8,r);
 else{constexpr float s=LATE?.125f:1.f;
    *reinterpret_cast<__half2*>(Y+g*n+8*m+2*u)=__floats2half2_rn(r.a*s,r.b*s);}
}
extern "C" int run18(int id,const U* X,U* Z,const U* W,H* Y,int n,cudaStream_t stream){
 if(n%32||n<=0)return -1;
 if(id<10)order18<<<64,32,0,stream>>>(X,Z);
 switch(id){
#define M(I,B,R,A,P,L) case I:mat18<B,R,A,P,L><<<n/(8*B*A),32*A,0,stream>>>(P?Z:X,W,Y,n);break;
 M(0,2,1,1,true,true) M(1,2,2,1,true,true) M(2,2,4,1,true,true)
 M(3,1,1,1,true,true) M(4,1,2,1,true,true) M(5,1,4,1,true,true)
 M(6,2,2,2,true,true) M(7,2,2,1,true,false) M(8,1,2,1,true,false)
 M(10,2,2,1,false,true) M(11,2,4,1,false,true) M(12,1,2,1,false,true) M(13,1,4,1,false,true)
 default:return -1;}
 return cudaPeekAtLastError();
}
