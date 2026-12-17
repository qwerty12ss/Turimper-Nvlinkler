#define OMIT14 0
#define PACK14 1
#include "retry14.cu"
#include "c4.cuh"
extern "C" int run(const half *q,const half *k,const int *table,const int *vis,
                   float *buf,int *ids,Meta *stats,float *audit,int rows,int width,int kb,int page,int method,cudaStream_t st) {
    if(rows<=0||rows>4096||width<64||width>137216||(!audit&&width<4608)||page<=0||page%64||kb%8||width%64||rows%16)return -1;
    dim3 all(width/64,rows/16),sample(64,rows/16);
    if(!audit) {
        int err=cudaMemsetAsync(reinterpret_cast<int*>(stats+rows)+rows,0,rows*1024,st);
        if(err)return err;
        if(method==4){
            order_q<<<(rows+31)/32,128,0,st>>>(q,buf,width,rows,4096);
            scores<16,false,false,true><<<sample,128,0,st>>>(k,table,vis,buf,rows,width,kb,page,stats,nullptr);
        }else filter_wmma<1,2,0><<<sample,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
        sample_cut<<<rows,512,0,st>>>(buf,width,vis,stats);
    }
    if(audit||method!=4)order_q<<<(rows+31)/32,128,0,st>>>(q,buf,audit?256:width,rows,audit?0:4096);
#define GO(M,S,F) scores<M,F,S><<<(S?dim3((rows+M-1)/M,width/64):dim3(width/64,(rows+M-1)/M)),M*8,0,st>>>(k,table,vis,buf,rows,width,kb,page,stats,audit)
#define PICK(M,S) if(audit){GO(M,S,false);}else{GO(M,S,true);}
    if(method==0){PICK(16,false)}
    else if(method==1){PICK(16,true)}
    else if(method==2){PICK(32,false)}
    else if(method==3||method==4){PICK(32,true)}
    else return -2;
    if(!audit){
        finish_accepted<<<rows,512,0,st>>>(buf,width,ids,stats,q,rows);
        filter_wmma<1,2,4><<<all,128,0,st>>>(q,k,table,vis,buf,rows,width,kb,page,stats);
        finish_retry<<<rows,512,0,st>>>(buf,width,vis,ids,stats);
    }
    return cudaPeekAtLastError();
}

// No new allocation. Reuse 1 MiB topk workspace until select9 starts.
extern "C" int dense(const half *q,const half *k,const int *table,const int *vis,
                     float *z,float *scratch,int rows,int width,int kb,int pg,cudaStream_t st) {
    if(rows<=0||rows>4608||rows%16||pg<=0||pg%64||kb%8||width<64||width%64||width>137216)return -1;
    for(int r=0;r<rows;r+=1024) {
        int n=std::min(1024,rows-r);
        order_q<<<(n+31)/32,128,0,st>>>(q+512*r,scratch,256,n,0);
        scores<32,false,true><<<dim3((n+31)/32,width/64),256,0,st>>>(
            k,table,vis+r,scratch,n,width,kb,pg,nullptr,z+r*width);
    }
    return cudaPeekAtLastError();
}
