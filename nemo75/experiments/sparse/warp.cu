#include "../../batch/experts.cu"
extern "C" int warp_group(int mode,const Bank* bank,int rows,const int* off,const int* order,const int* inv,
                         const float* prob,const half* x,half* h,float* y,float* output,Tile* tiles,int filter,cudaStream_t s){
#define WARP(M,N) run<M,N>(*bank,rows,off,order,inv,prob,x,h,y,output,tiles,s,filter)
    switch(mode){
        case 0: WARP(64,32);break;
        case 1: WARP(80,32);break;
        case 2: WARP(96,32);break;
        case 3: WARP(128,16);break;
        case 4: WARP(96,16);break;
        case 5: WARP(64,16);break;
        case 6: WARP(48,32);break;
        case 7: WARP(48,64);break;
        case 8: WARP(128,32);break;
        default:return -1;
    }
#undef WARP
    return int(cudaGetLastError());
}
