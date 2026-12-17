#include "head14/head14.cu"
__global__ void orderH(const U* __restrict__ x,U* __restrict__ z){
 int l=threadIdx.x&31,t=blockIdx.x/4,i=blockIdx.x%4;
 int start=(l>>2)*1024+t*64+16*i+(l&3);
 *reinterpret_cast<uint4*>(z+blockIdx.x*128+l*4)=make_uint4(x[start],x[start+4],x[start+8],x[start+12]);
}
template<bool CG> D void packet(const U* w,U (&p)[12]){
 #pragma unroll
 for(int i=0;i<3;i++){
    uint4 b;
    if constexpr(CG)asm("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"l"(w+128*i));
    else b=*reinterpret_cast<const uint4*>(w+128*i);
    p[4*i]=b.x;p[4*i+1]=b.y;p[4*i+2]=b.z;p[4*i+3]=b.w;
 }
}
template<int R,bool BR,bool LATE,bool CG,bool PX,int WARPS>
__global__ void head18(const U *__restrict__ X,const U *__restrict__ W,const T*__restrict__ M,H *__restrict__ Y){
    int lane=threadIdx.x&31,u=lane&3,g=lane>>2;
    int m=blockIdx.x*WARPS+threadIdx.x/32;
    int c=m*16+g;
    F4 r={0,0,0,0};
    #pragma unroll R
    for(int t=0;t<16;t++){
        U p[12],q[12],a[16],b[16],x[16];
        const U* w=W+(m*16+t)*768+lane*4;
        const T* shifts=M+(m*16+t)*16+g;
        U la=shifts[0],lb=shifts[8];
        packet<CG>(w,p); packet<CG>(w+384,q);
        #pragma unroll
        for(int j=0;j<4;j++){
            if constexpr(PX){
                uint4 v=*reinterpret_cast<const uint4*>(X+512*t+128*j+4*lane);
                x[4*j]=v.x;x[4*j+1]=v.y;x[4*j+2]=v.z;x[4*j+3]=v.w;
            }else{
                #pragma unroll
                for(int i=0;i<4;i++)x[4*j+i]=X[g*1024+t*64+16*j+4*i+u];
            }
        }
        decode(a,p);decode(b,q);
        if(!BR||__any_sync(0xffffffffu,la|lb)){
            #pragma unroll
            for(int j=0;j<16;j++){a[j]+=la*65537u;b[j]+=lb*65537u;}
        }
        #pragma unroll
        for(int j=0;j<16;j++)mma(r,LATE?a[j]:scaled(a[j],.125f),LATE?b[j]:scaled(b[j],.125f),x[j]);
    }
    constexpr float s=LATE?.125f:1.f;
    constexpr int n=124160;
    Y[2*u*n+c]=__float2half_rn(r.a*s);
    Y[2*u*n+c+8]=__float2half_rn(r.c*s);
    Y[(2*u+1)*n+c]=__float2half_rn(r.b*s);
    Y[(2*u+1)*n+c+8]=__float2half_rn(r.d*s);
}
extern "C" int h18(int id,const U* X,U* Z,const U* W,const T*M,H*Y,cudaStream_t stream){
 if(id&8)orderH<<<64,32,0,stream>>>(X,Z);
 switch(id){
#define H18(I,R,BR,LATE,CG,PX,A) case I:head18<R,BR,LATE,CG,PX,A><<<7760/A,32*A,0,stream>>>(PX?Z:X,W,M,Y);break;
#define HS(I,X) H18(I,1,true,true,true,X,1) H18(I+1,1,false,true,true,X,1) H18(I+2,2,true,true,true,X,1) H18(I+3,2,false,true,true,X,1) H18(I+4,1,true,false,true,X,1) H18(I+5,1,true,true,false,X,1) H18(I+6,1,true,true,true,X,2) H18(I+7,2,true,true,true,X,2)
 HS(0,false) HS(8,true)
 default:return -1;}
 return cudaPeekAtLastError();
}
