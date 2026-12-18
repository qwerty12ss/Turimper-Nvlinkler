#include <cuda_fp16.h>
#include <cuda_runtime.h>
constexpr int L=768;
__device__ float act(float x){
    float t=16.f*tanhf(fmaxf(0.f,x)*0.0625f);
    return t*t;
}
#include "../../decode/matw.cuh"
#include "rows.cuh"
template<int W,int K,int LANES>
void launch(int mode,int n,const half* w,const float* x,float* y,int stride,cudaStream_t s){
#define PANEL(R,U,T) panel<W,K,false,LANES,R,U><<<n/(T/LANES*R),T,0,s>>>(w,x,y,stride)
    switch(mode){
        case 0:PANEL(1,1,128);break;
        case 1:PANEL(1,2,128);break;
        case 2:PANEL(1,4,128);break;
        case 3:PANEL(2,1,128);break;
        case 4:PANEL(2,2,128);break;
        case 5:PANEL(4,1,128);break;
        case 6:PANEL(1,1,64);break;
        case 7:PANEL(2,1,64);break;
        case 8:PANEL(1,2,64);break;
        case 9:PANEL(2,2,64);break;
        case 10:PANEL(1,1,256);break;
        case 11:PANEL(2,1,256);break;
    }
#undef PANEL
}
extern "C" int bench(int mode,int width,int n,int k,const half* w,const float* x,float* y,int stride,cudaStream_t s){
    if(mode<0 || mode>11 || (n%16)!=0)return -1;
#define SHAPE(K,LN) if(k==K){if(width==2)launch<2,K,LN>(mode,n,w,x,y,stride,s);else launch<3,K,LN>(mode,n,w,x,y,stride,s);}
    SHAPE(3072,32)
    else SHAPE(1536,32)
    else SHAPE(4096,32)
    else SHAPE(2048,16)
    else SHAPE(6144,16)
    else return -2;
#undef SHAPE
    return (int)cudaGetLastError();
}
