#include "../../batch/radix.cuh"
extern "C" int new_select(int mode,int rows,int first,int stride,const float* scores,int* out,cudaStream_t stream){
    if(stride%4)return -1;
    #define GO(V,G) wide_radix::select<V,G><<<rows,512,0,stream>>>(scores,stride,first,out)
    switch(mode){
        case 0: GO(4,true);break;
        case 1: GO(8,true);break;
        case 2: GO(16,true);break;
        case 3: GO(8,false);break;
        default:return -1;
    }
    #undef GO
    return int(cudaGetLastError());
}
