static const half* shards[5];
static int flags=0;
static cudaStream_t parallel;
static cudaEvent_t ready,returned;
extern "C" const char* split_config(const half** weights,int value) {
    try{
        memcpy(shards,weights,sizeof(shards));
        flags=value;
        if(!parallel){
            CK(cudaSetDevice(1));
            CK(cudaStreamCreateWithFlags(&parallel,cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&returned,cudaEventDisableTiming));
            CK(cudaSetDevice(0));
            CK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        }
    }GUARD;
}
template<int I,int K,int N,bool activate=false>
static void both(const half* w,const float* x,float* y) {
    if(!(flags&(1<<I))){
        mat<K,activate><<<N/4,128,0,main>>>(w,x,y);
        return;
    }
    CK(cudaEventRecord(ready,main));
    mat<K,activate><<<N/8,128,0,main>>>(w,x,y);
    CK(cudaSetDevice(1));
    CK(cudaStreamWaitEvent(parallel,ready));
    auto u=p[1];
    copy<<<K/256,256,0,parallel>>>(u->joined,x);
    mat<K,activate><<<N/8,128,0,parallel>>>(shards[I],u->joined,u->x);
    copy<<<N/512,256,0,parallel>>>(y+N/2,u->x);
    CK(cudaEventRecord(returned,parallel));
    CK(cudaSetDevice(0));
    CK(cudaStreamWaitEvent(main,returned));
}
__global__ void shortlist(const int* pos,int* ids,int head){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    ids[i]=i<head?i:max(0,*pos+1-2048)+i;
}
// Drafts only. The target still selects exactly its own top 2048 at every layer.
static void recent(const IndexLayer& index,const float* x,const float* mix,const int* pos,float* y) {
    using namespace nano_decode;
    Temp* u=temp[0];
    mat<D><<<33,128,0,main>>>(index.kw,x,u->kw);
    ln<128><<<1,128,0,main>>>(u->kw,index.kwt,index.kb,u->keys);
    save<<<16,256,0,main>>>(u,index.table,mix,pos);
    shortlist<<<8,256,0,main>>>(pos,u->ids,(flags&64)?512:32);
    nano_attention::Args args={u->query,nullptr,u->ids,0,4096,u->context,u->partial,u->lse,pos,index.table};
    nano_attention::attend<<<dim3(1,128),128,0,main>>>(args);
    nano_attention::reduce_splits<<<16,256,0,main>>>(args,128);
    unpack<<<16,256,0,main>>>(u->context,y);
}
