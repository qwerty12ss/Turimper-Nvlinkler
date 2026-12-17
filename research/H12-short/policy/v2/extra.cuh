__device__ __constant__ int option13;
extern "C" int config13(int v){
    if(v<0||v>7)return cudaErrorInvalidValue;
    return cudaMemcpyToSymbol(option13,&v,sizeof(v));
}
#if H12_TEST
extern "C" int snapshot13(void *data){
    if(!data)return cudaErrorInvalidValue;
    return cudaMemcpyFromSymbol(data,pol,sizeof(pol));
}
extern "C" int bytes13(){return sizeof(Policy);}
#endif

// Each lane owns one accepted token and one suffix length. The previous
// tokens and output form a read-only 16-entry register file for the update.
__device__ __forceinline__ void learn13(const int* tokens,const int* out,int count) {
    constexpr unsigned FULL=0xffffffff;
    int lane=threadIdx.x;
    int seen=pol.seen;
    int avail=seen?seen:1;
    int cell=0;
    if(lane<8)cell=seen?pol.prev[lane]:(lane?0:tokens[0]);
    else if(lane<16)cell=out[lane-8];
    int u=lane>>2,length=(1+(lane&3))*2;
    bool valid=u<count && length<=u+avail;
    int tok=__shfl_sync(FULL,cell,8+u);
    unsigned key=2166136261u;
    #pragma unroll
    for(int k=0;k<8;k++){
        int source=(k<u)?7+u-k:k-u;
        int previous=__shfl_sync(FULL,cell,source);
        if(k<length)key=extend(key,previous);
    }
    int addr=key&32767;
    unsigned match=__match_any_sync(FULL,valid?addr:(32768+lane));
    // Both repeated suffixes and unrelated keys with the same low bits must
    // retain the original chronological update order. The fallback runs
    // before ANY state write in this warp.
    if(__any_sync(FULL,__popc(match)>1)){
        if(!lane){
            if(!pol.seen)learn_token(tokens[0]);
            for(int j=0;j<count;j++)learn_token(out[j]);
        }
        return;
    }
    int pos=(lane<count)?7+count-lane:lane-count;
    int newest=__shfl_sync(FULL,cell,pos);
    __syncwarp();
    if(valid){
        Entry& slot=pol.hist[addr];
        int n=(slot.run && slot.key==key && slot.next==tok)?min(slot.run+1,8):1;
        slot={key,tok,n};
    }
    if(lane<8)pol.prev[lane]=newest;
    if(!lane)pol.seen=min(avail+count,8);
}

// Low halfwarp holds the current path's eight most recent token IDs in
// registers. Its longest matching suffix is identical to context().
__device__ __forceinline__ void context13(const Node* tree,int u,int d,int lane,int& pred,float& z){
    constexpr unsigned LOW=0xffff;
    int tok=0;
    if(lane<8)tok=lane<d?tree[tree[u].path[d-lane]].token:pol.prev[lane-d];
    int length=2*(lane+1);
    unsigned key=2166136261u,selected=0;
    #pragma unroll
    for(int k=0;k<8;k++){
        int x=__shfl_sync(LOW,tok,k,16);
        key=extend(key,x);
        if(k%2 && (k+1)==length)selected=key;
    }
    Entry e{};
    if(lane<4 && length<=d+pol.seen){
        e=pol.hist[selected&32767];
        if(e.key!=selected)e.run=0;
    }
    unsigned mask=__ballot_sync(LOW,e.run>0);
    int best=mask?31-__clz(mask):0;
    pred=__shfl_sync(LOW,e.next,best,16);
    int run=__shfl_sync(LOW,e.run,best,16);
    if(!mask)pred=-1;
    z=(best==3?3.5f:best==2?2.3f:best==1?1.1f:.25f)*(run>=2?1.65f:1.f);
    if(!mask)z=0;
}
