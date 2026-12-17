// Separate request-local summary of up to 512 prefill token IDs.
// The empty value has y=0. The sign bit marks contradictory continuations.
// Host and device use the same per-token hash as the verified history table.
static __device__ uint2 prefill19[8192];
static __device__ __constant__ int rule19;
static inline unsigned extend_host19(unsigned key,int tok){
    key=(key^(unsigned(tok)+1u))*16777619u;
    return key^(key>>16);
}
static inline void summarize19(uint2* table,const int* ids,int n,bool odd){
    for(int j=1;j<n;j++){
        if(unsigned(ids[j])>=248320u)continue;
        unsigned h=2166136261u;
        for(int k=1;k<=8 && j-k>=0;k++){
            if(unsigned(ids[j-k])>=248320u)break;
            h=extend_host19(h,ids[j-k]);
            if(k==1||(!odd && k%2))continue;
            uint2& x=table[h&8191];
            unsigned next=unsigned(ids[j])+1u;
            bool ambiguous=x.x==h && x.y && x.y!=next;
            x=make_uint2(h,next|(ambiguous?0x80000000u:0u));
        }
    }
}
extern "C" int prefill_policy19(const int* tokens,int count,int arm,cudaStream_t stream){
    if(arm<48||arm>63||count<0||count>512||(count&&!tokens))return cudaErrorInvalidValue;
    // Called only outside CUDA graph capture, before first replay of one request.
    cudaStreamCaptureStatus state;
    cudaError_t e=cudaStreamIsCapturing(stream,&state);
    if(e!=cudaSuccess)return e;
    if(state!=cudaStreamCaptureStatusNone)return cudaErrorStreamCaptureUnsupported;
    uint2 table[8192]{};
    summarize19(table,tokens,count,arm<50);
    void* dst=nullptr;
    e=cudaGetSymbolAddress(&dst,prefill19);
    if(e!=cudaSuccess)return e;
    e=cudaMemcpyAsync(dst,table,sizeof(table),cudaMemcpyHostToDevice,stream);
    if(e!=cudaSuccess)return e;
    return cudaStreamSynchronize(stream);
}
