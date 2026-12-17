// Direct K7 draft projections for SM75. 16 output channels x 8 positions per warp.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
using U = unsigned;
struct F4 {float a,b,c,d;};
__device__ __forceinline__ void mma(F4 &r, U a, U b, U c) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(r.a),"+f"(r.b),"+f"(r.c),"+f"(r.d) : "r"(a),"r"(b),"r"(c));
}
__device__ __forceinline__ void output(half *Y, int n, int t, int c, F4 r) {
    Y[ t   *n+c  ]=__float2half_rn(r.a);
    Y[(t+1)*n+c  ]=__float2half_rn(r.b);
    Y[ t   *n+c+8]=__float2half_rn(r.c);
    Y[(t+1)*n+c+8]=__float2half_rn(r.d);
}
template<int ILP, int FORMAT, int WARPS=1>
__global__ void direct(const U *__restrict__ X,const U *__restrict__ W,
                       half *__restrict__ Y,int n,int k) {
    // All supported K are multiples of 256.
    int tid=threadIdx.x&31, u=tid&3, g=tid>>2;
    int chunk=blockIdx.x*WARPS+threadIdx.x/32;
    int c=chunk*16+g;
    F4 r={0,0,0,0};
    for(int kk=0; kk<k; kk+=ILP*32){
        uint4 av[ILP],bv[ILP];
        U x[ILP][4];
        #pragma unroll
        for(int i=0;i<ILP;i++){
            int base=kk+i*32;
            if constexpr(FORMAT==0) {
                const uint4 *p=reinterpret_cast<const uint4*>(W)+(chunk*(k/32)+(base/32))*64+tid;
                av[i]=p[0];
                bv[i]=p[32];
            } else if constexpr(FORMAT==1) {
                U a[4],b[4];
                #pragma unroll
                for(int j=0;j<4;j++){
                    a[j]=W[((c+0)*k+base)/2+u+4*j];
                    b[j]=W[((c+8)*k+base)/2+u+4*j];
                }
                av[i]=make_uint4(a[0],a[1],a[2],a[3]);
                bv[i]=make_uint4(b[0],b[1],b[2],b[3]);
            } else {
                const uint4 *p=reinterpret_cast<const uint4*>(W)+(c*k+base)/8+u;
                av[i]=p[0];
                bv[i]=p[k];
            }
            #pragma unroll
            for(int j=0;j<4;j++) x[i][j]=X[(g*k+base)/2+u+4*j];
        }
        #pragma unroll
        for(int i=0;i<ILP;i++) {
            mma(r,av[i].x,bv[i].x,x[i][0]);
            mma(r,av[i].y,bv[i].y,x[i][1]);
            mma(r,av[i].z,bv[i].z,x[i][2]);
            mma(r,av[i].w,bv[i].w,x[i][3]);
        }
    }
    output(Y,n,2*u,c,r);
}
__global__ void pieces(const U *__restrict__ X,const U *__restrict__ W,float4 *__restrict__ P,
                       int n,int k,int parts,int size) {
    int t=threadIdx.x,u=t&3,g=t>>2,c=blockIdx.x*16+g;
    int z=blockIdx.z,start,end;
    if(size>0){start=z*size;end=min(k,start+size);}
    else if(size>-256){
        int unit=-size;
        start=((k/unit*z)/parts)*unit;
        end=((k/unit*(z+1))/parts)*unit;
    } else {
        int unit=-size/256, small=k/unit/parts,large=k/unit%parts;
        start=(z*small+min(z,large))*unit;
        end=start+(small+(z<large ? 1:0))*unit;
    }
    F4 r={0,0,0,0};
    #pragma unroll 4
    for(int kk=start;kk<end;kk+=8) {
        mma(r,W[(c*k+kk)/2+u],W[((c+8)*k+kk)/2+u],X[(g*k+kk)/2+u]);
    }
    P[z*n*2+blockIdx.x*32+t]=make_float4(r.a,r.b,r.c,r.d);
}

__device__ __forceinline__ float f16(float f){return __half2float(__float2half_rn(f));}
__device__ __forceinline__ float add(float x,float y,bool round){return round? f16(x+y) : x+y; }
__global__ void reduce6(const float *__restrict__ P, half *__restrict__ Y,int n,int mode){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=8*n)return;
    int t=(i/4)%32,g=t>>2,u=t&3;
    int c=(i/128)*16+g+((i%4)/2)*8;
    float a[6];
    #pragma unroll
    for(int z=0;z<6;z++) {
        float v=P[z*8*n+i];
        a[z]=(mode&1) ? f16(v) : v;
    }
    bool h=mode&2;
    int ord=mode>>2;
    float r=0;
    if(ord==0){
        #pragma unroll
        for(int j=0;j<6;j++)r=add(r,a[j],h);
    }else if(ord==1){
        r=add(add(add(a[0],a[1],h),add(a[2],a[3],h),h),add(a[4],a[5],h),h);
    }else if(ord==2){
        r=add(add(add(a[0],a[4],h),a[2],h),add(add(a[1],a[5],h),a[3],h),h);
    }else if(ord==3){
        r=add(add(add(a[0],a[3],h),add(a[1],a[4],h),h),add(a[2],a[5],h),h);
    }else if(ord==4){
        r=add(add(add(a[0],a[2],h),a[4],h),add(add(a[1],a[3],h),a[5],h),h);
    }else{
        #pragma unroll
        for(int j=5;j>=0;j--)r=add(r,a[j],h);
    }
    Y[(2*u+i%2)*n+c]=__float2half_rn(r);
}
extern "C" int dg12(int id,const U *X,const U *W,half *Y,int n,int k,cudaStream_t stream){
    if(n%32 || k%256)return 10001;
#define LAUNCH(index,ilp,fmt,warps) case index: direct<ilp,fmt,warps><<<n/(16*warps),32*warps,0,stream>>>(X,W,Y,n,k);break;
#define FORMAT(index,fmt,warps) LAUNCH(index,1,fmt,warps) LAUNCH(index+1,2,fmt,warps) LAUNCH(index+2,4,fmt,warps) LAUNCH(index+3,8,fmt,warps)
    switch(id){
        FORMAT(0,0,1)
        FORMAT(4,1,1)
        FORMAT(8,2,1)
        FORMAT(12,0,2)
        default:return 10002;
    }
    return cudaGetLastError();
}
extern "C" int dg12split(int size, const U *X, const U *W,float *P,int n,int k,cudaStream_t stream){
    if(k%128||size%8||n%16||size==0)return 10003;
    pieces<<<dim3(n/16,1,6),32,0,stream>>>(X,W,reinterpret_cast<float4*>(P),n,k,6,size);
    return cudaGetLastError();
}
extern "C" int dg12reduce(int mode, const float *P,half *Y,int n,cudaStream_t stream){
    reduce6<<<(8*n+127)/128,128,0,stream>>>(P,Y,n,mode);
    return cudaGetLastError();
}
