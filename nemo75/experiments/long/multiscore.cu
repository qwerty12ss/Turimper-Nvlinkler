#define DRAFT_ONLY
#include "../../sm75.cu"
#include "../../decode/multiscore.cuh"
__global__ void original(const float* q,const float* kw,half** table,const int* pos,float* scores,int stride){
    int j=blockIdx.y;
    nano_decode::score_row(q+j*512,kw+j*132,scores+j*stride,table,*pos+1+j);
}
extern "C" int many_score(int width,int n,int blocks,const float* q,const float* kw,half** table,const int* pos,float* scores,cudaStream_t stream){
    if(!blocks)original<<<dim3(512,width),128,0,stream>>>(q,kw,table,pos,scores,n);
    else if(width==2)many_query::score<2><<<blocks,128,0,stream>>>(q,kw,table,pos,scores,n);
    else many_query::score<3><<<blocks,128,0,stream>>>(q,kw,table,pos,scores,n);
    return int(cudaGetLastError());
}
