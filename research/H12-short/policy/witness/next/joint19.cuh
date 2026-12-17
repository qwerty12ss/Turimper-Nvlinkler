// Lanes 0..6 compute suffix lengths 2..8. The same key probes verified
// history and prefill; uneven lengths are only used by the full variant.
__device__ __forceinline__ void context19(const Node* tree,int u,int d,int lane,
                                      int& pred,float& z,int& prevlen,int& hint,int& hintlen){
    int len=lane+2;
    Entry e{};
    unsigned guess=0;
    if(len<=8 && len<=d+pol.seen && (!(lane&1) || rule19==1)){
        unsigned key=2166136261u;
        #pragma unroll
        for(int k=0;k<8;k++)if(k<len){
            int t=k<d?tree[tree[u].path[d-k]].token:pol.prev[k-d];
            key=extend(key,t);
        }
        uint2 x=prefill19[key&8191];
        if(!(lane&1)){
            e=pol.hist[key&32767];
            if(e.key!=key)e.run=0;
        }
        if(x.x==key && !(x.y&0x80000000u))guess=x.y;
    }
    unsigned mask=__ballot_sync(0xffff,e.run>0);
    unsigned pref=__ballot_sync(0xffff,guess!=0);
    int h=mask?31-__clz(mask):0;
    int p=pref?31-__clz(pref):0;
    pred=__shfl_sync(0xffff,e.next,h,16);
    int run=__shfl_sync(0xffff,e.run,h,16);
    hint=int(__shfl_sync(0xffff,guess,p,16))-1;
    prevlen=mask?h+2:0;
    hintlen=pref?p+2:0;
    if(!mask)pred=-1;
    z=(h==6?3.5f:h==4?2.3f:h==2?1.1f:.25f)*(run>=2?1.65f:1.f);
    if(!mask)z=0;
}
