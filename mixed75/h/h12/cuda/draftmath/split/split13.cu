// Exact cuBLAS slice geometry for 8x2048 @ 512x2048^T, only the DFlash2 grouped projections.
// Reuse P13's codec and mma.sync implementation. No target-expert changes.
#include "../p13/p13.cu"
template<int M>
__global__ void project(const U *__restrict__ X,const U *__restrict__ W,H *__restrict__ Out){
    constexpr int k=2048,n=512;
    int lane=threadIdx.x,group=lane/4,u=lane%4;
    int m=blockIdx.x,z=blockIdx.z,c=m*16+group;
    int begin=z*3,stop=min(begin+3,16);
    F4 r={0,0,0,0};
    #pragma unroll 1
    for(int t=begin;t<stop;t++){
        U a[16],b[16],x[16];
        if constexpr(M==0){
            #pragma unroll
            for(int j=0;j<16;j++){
                a[j]=W[(c+0)*1024+t*64+4*j+u];
                b[j]=W[(c+8)*1024+t*64+4*j+u];
            }
        } else if constexpr(M==1){
            #pragma unroll
            for(int j=0;j<4;j++){
                const uint4 *h=reinterpret_cast<const uint4*>(W)+(m*64+t*4+j)*64+lane;
                uint4 aa=h[0],bb=h[32];
                a[4*j]=aa.x;a[4*j+1]=aa.y;a[4*j+2]=aa.z;a[4*j+3]=aa.w;
                b[4*j]=bb.x;b[4*j+1]=bb.y;b[4*j+2]=bb.z;b[4*j+3]=bb.w;
            }
        } else {
            int wi=at(m,t,k,lane);
            U p[13],q[13];
            #pragma unroll
            for(int j=0;j<3;j++){
                const U *h=W+loc(wi,lane,j*4);
                uint4 lo=readv(h),hi=readv(h+416);
                p[4*j]=lo.x;p[4*j+1]=lo.y;p[4*j+2]=lo.z;p[4*j+3]=lo.w;
                q[4*j]=hi.x;q[4*j+1]=hi.y;q[4*j+2]=hi.z;q[4*j+3]=hi.w;
            }
            p[12]=read_cg(W+wi+384);
            q[12]=read_cg(W+wi+384+416);
            restore(p,a);restore(q,b);
        }
        #pragma unroll
        for(int j=0;j<16;j++)x[j]=X[(group*k+t*128)/2+4*j+u];
        #pragma unroll
        for(int j=0;j<16;j++){
            U v=M==2?scale(a[j],.125f):a[j];
            U w=M==2?scale(b[j],.125f):b[j];
            mma(r,v,w,x[j]);
        }
    }
    emit<(M==3)>(Out+z*4096,n,2*u,c,8,r);
}
D H coeff(const H *p){
    float z=__half2float(*p);
    #pragma unroll
    for(int j=1;j<6;j++)z=__fadd_rn(z,__half2float(p[4096*j]));
    return __float2half_rn(z);
}
D H conv(H x,H y,H u,H v,float d0,float d1,int row,bool divide){
    float b=row?__fmul_rn(__fadd_rn(__half2float(v),d1),__half2float(y)):0.f;
    float a=__fmaf_rn(__fadd_rn(__half2float(u),d0),__half2float(x),b);
    H h=__float2half_rn(a);
    return divide?__hmul(h,__float2half_rn(0.03125f)):h;
}
template<int VEC, int THREADS>
__global__ void prepare(const H *__restrict__ X,const H *__restrict__ B,const H *__restrict__ P,
                        H *__restrict__ Out,H *__restrict__ Coeff,int divide){
    int tid=threadIdx.x;
    int off=(blockIdx.x*THREADS+tid)*VEC;
    int c=off&2047,row=off>>11;
    constexpr int SG=16/VEC;
    int part=tid%4;
    int index=row*512+part*128+c/16;
    H d=coeff(P+index);
    if(tid%SG<4)Coeff[index]=d;
    float v=__half2float(d);
    float d0=__shfl_sync(0xffffffffu,v,0,SG);
    float d1=__shfl_sync(0xffffffffu,v,1,SG);
    if constexpr(VEC==2){
        __half2 x=*reinterpret_cast<const __half2*>(X+off);
        __half2 y=*reinterpret_cast<const __half2*>(X+off-(row?2048:0));
        __half2 a=*reinterpret_cast<const __half2*>(B+c);
        __half2 b=*reinterpret_cast<const __half2*>(B+2048+c);
        H lo=conv(x.x,y.x,a.x,b.x,d0,d1,row,divide);
        H hi=conv(x.y,y.y,a.y,b.y,d0,d1,row,divide);
        *reinterpret_cast<__half2*>(Out+off)=__halves2half2(lo,hi);
    }else{
        #pragma unroll
        for(int i=0;i<4;i++)Out[off+i]=conv(X[off+i],X[off+i-(row?2048:0)],B[c+i],B[2048+c+i],d0,d1,row,divide);
    }
}
extern "C" int split13(int code,const U *X,const U *W,const H *B,H *P,H *Out,H *Coeff,int divide,cudaStream_t stream){
#define MAT(j) case j:project<j><<<dim3(32,1,6),32,0,stream>>>(X,W,P);break;
    switch(code/4){
        MAT(0) MAT(1) MAT(2) MAT(3)
        default:return -1;
    }
#define FIN(j,v,t) case j:prepare<v,t><<<16384/(v*t),t,0,stream>>>(reinterpret_cast<const H*>(X),B,P,Out,Coeff,divide);break;
    switch(code%4){
        FIN(0,2,64) FIN(1,2,128) FIN(2,4,32) FIN(3,4,64)
        default:return -1;
    }
    return cudaGetLastError();
}
