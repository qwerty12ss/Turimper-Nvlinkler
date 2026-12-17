// Optional one-token fallback; the primary suffix table remains byte identical.
// uint4 members: key, next token (MSB = consecutive match), occurrences, matches.
__device__ uint4 single14[8192];
__device__ __forceinline__ void update14(unsigned key,int tok){
    uint4 x=single14[key&8191u];
    bool match=x.x==key&&x.z;
    bool again=match && (x.y&0x7fffffffu)==unsigned(tok);
    x=make_uint4(key,unsigned(tok)|(again?0x80000000u:0),match?x.z+1:1,match?x.w+unsigned(again):0);
    single14[key&8191u]=x;
}
__device__ __forceinline__ void learn14(const int* tokens,const int* out,int count){
    int i=threadIdx.x;
    int first=pol.seen?pol.prev[0]:tokens[0];
    unsigned key=i<count?extend(2166136261u,i?out[i-1]:first):0;
    int addr=i<count?int(key&8191u):8192+i;
    unsigned match=__match_any_sync(0xffffffff,addr);
    if(__any_sync(0xffffffff,__popc(match)>1)){
        if(!i)for(int j=0;j<count;j++)update14(extend(2166136261u,j?out[j-1]:first),out[j]);
    }else if(i<count)update14(key,out[i]);
}
__device__ __forceinline__ int predict14(const Node* tree,int u,int d){
    if(!d&&!pol.seen)return -1;
    unsigned key=extend(2166136261u,d?tree[u].token:pol.prev[0]);
    uint4 x=single14[key&8191u];
    if(x.x!=key || !(x.y&0x80000000u) || x.z<2 || 2*x.w<x.z-1)return -1;
    return int(x.y&0x7fffffffu);
}
