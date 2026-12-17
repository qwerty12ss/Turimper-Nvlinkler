// QSA SM75. Reuse H14's exact retry, ordered top-512 and FP32 thresholds.
// See mixed75/h/h9/SEPPiA-LICENSE for the upstream selection code.
#define OMIT14 0
#define PACK14 1
#include "retry14.cu"
#include "scores.cuh"

extern "C" int compact(const half *q,const half *k,const int *table,const int *vis,
                       float *buf,int *ids,Meta *stats,int rows,int width,int kb,int page,cudaStream_t st) {
    if(rows<=0||rows>1004||width<49152||width>137216||page<=0||page%64||
       kb%8||width%64||rows%16)return -1;
    dim3 all(width/64,rows/16),sample(64,rows/16);
    int err=cudaMemsetAsync(reinterpret_cast<int*>(stats+rows)+rows,0,rows*1024,st);
    if(err)return err;
    order_q<<<(rows+31)/32,128,0,st>>>(q,buf,width,rows,4096);
    scores<16,false,true><<<sample,128,0,st>>>(k,table,vis,buf,rows,width,kb,page,stats,nullptr);
    sample_cut<<<rows,512,0,st>>>(buf,width,vis,stats);
    scores<32,true><<<dim3((rows+31)/32,width/64),256,0,st>>>(k,table,vis,buf,rows,width,kb,page,stats,nullptr);
    finish_accepted<<<rows,512,0,st>>>(buf,width,ids,stats,q,rows);
    filter_wmma<1,2,4><<<all,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
    finish_retry<<<rows,512,0,st>>>(buf,width,vis,ids,stats);
    return cudaPeekAtLastError();
}
// No new allocation. Reuse 1 MiB topk workspace until select9 starts.
extern "C" int dense(const half *q,const half *k,const int *table,const int *vis,
                     float *z,float *scratch,int rows,int width,int kb,int pg,cudaStream_t st) {
    if(rows<=0||rows>4608||rows%16||pg<=0||pg%64||kb%8||width<64||width%64||width>137216)return -1;
    for(int r=0;r<rows;r+=1024) {
        int n=std::min(1024,rows-r);
        order_q<<<(n+31)/32,128,0,st>>>(q+512*r,scratch,256,n,0);
        scores<32,false><<<dim3((n+31)/32,width/64),256,0,st>>>(
            k,table,vis+r,scratch,n,width,kb,pg,nullptr,z+r*width);
    }
    return cudaPeekAtLastError();
}
