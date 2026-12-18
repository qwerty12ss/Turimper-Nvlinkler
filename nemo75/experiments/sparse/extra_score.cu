#include "../../batch/score.cu"
extern "C" int extra_score(int mode,int rows,int first,int stride,const half* q,const half* k,const float* w,float* scores,cudaStream_t s){
#define GO(M,N) idx75::score<M,N><<<dim3((stride+4*M-1)/(4*M),(rows+N-1)/N),128,0,s>>>(rows,first,stride,q,k,w,scores)
    switch(mode){
        case 0: GO(16,16);break;
        case 1: GO(16,32);break;
        case 2: GO(16,48);break;
        case 3: GO(16,64);break;
        case 4: GO(32,24);break;
        case 5: GO(32,32);break;
        case 6: GO(32,40);break;
        case 7: GO(48,16);break;
        case 8: GO(48,24);break;
        default:return -1;
    }
    #undef GO
    return int(cudaGetLastError());
}
