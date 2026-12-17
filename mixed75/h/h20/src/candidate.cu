// Best-first seven-edge DFlash2 lattice, following Seppia #107.
// Topological order permits direct parent loads from the eight GDN state slots.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <cmath>

namespace sm75tree {
// History-only variant selected on the edit set. No suffix or shadow trees.
struct Entry { unsigned key; int next; int run; };
struct Policy {
 Entry hist[32768];
 int prev[8], seen;
};
static __device__ Policy pol;
// Keys (left,right) -> middle only from the same prompt and committed output.
// Zero in .y means empty. A complete key is checked on every hit.
static __device__ uint2 bridge20[8192];
static __device__ __constant__ int mode20;
__host__ __device__ inline unsigned span_key20(int left,int right){
    unsigned key=2166136261u;
    key=(key^(unsigned(left)+1u))*16777619u;
    key^=key>>16;
    key=(key^(unsigned(right)+1u))*16777619u;
    return key^(key>>16);
}
__host__ __device__ inline void learn20(uint2 *memory,int left,int mid,int right){
    if(unsigned(left)>=248320u||unsigned(mid)>=248320u||unsigned(right)>=248320u)return;
    unsigned h=span_key20(left,right);
    memory[h&8191]=make_uint2(h,unsigned(mid)+1u);
}
static inline void summarize20(uint2* memory,const int* ids,int count){
    for(int j=2;j<count;++j)learn20(memory,ids[j-2],ids[j-1],ids[j]);
}
__device__ __forceinline__ void commit20(int first,const int *out,int n){
    // One writer, chronological replacement in case of collisions.
    int seen=pol.seen?pol.seen:1;
    int left=pol.prev[1],mid=pol.seen?pol.prev[0]:first;
    #pragma unroll 1
    for(int k=0;k<n;++k){
        int right=out[k];
        if(seen>=2)learn20(bridge20,left,mid,right);
        ++seen;left=mid;mid=right;
    }
}
__device__ __forceinline__ int suggest20(int left,int current,const int *right,int lane){
    int guess=-1;
    if(lane<4){
        unsigned h=span_key20(left,right[lane]);
        uint2 x=bridge20[h&8191];
        if(h && x.x==h)guess=int(x.y)-1;
    }
    if(mode20==2){
        // Empty proposals and those absent from the current top 16 are skipped.
        int selected=-1;
        #pragma unroll
        for(int k=3;k>=0;k--){
            int b=__shfl_sync(0xffff,guess,k,16);
            if(__any_sync(0xffff,b>=0 && current==b))selected=b;
        }
        return selected;
    }
    unsigned keep=__ballot_sync(0xffff,guess>=0);
    return __shfl_sync(0xffff,guess,max(0,__ffs(keep)-1),16);
}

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
    if(arm<48||arm>71||count<0||count>512||(count&&!tokens))return cudaErrorInvalidValue;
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
    if(arm>=64){
        uint2 spans[8192]{};
        summarize20(spans,tokens,count);
        e=cudaGetSymbolAddress(&dst,bridge20);
        if(e!=cudaSuccess)return e;
        e=cudaMemcpyAsync(dst,spans,sizeof(spans),cudaMemcpyHostToDevice,stream);
        if(e!=cudaSuccess)return e;
        return cudaStreamSynchronize(stream);
    }
    return cudaStreamSynchronize(stream);
}

// Optional one-token fallback; the primary suffix table remains byte identical.
// uint4 members: key, next token (MSB = consecutive match), occurrences, matches.
__device__ uint4 single14[8192];
// Up to two earlier completed windows, seven pairs each plus a zero key at slot 0.
__device__ uint2 witness16[16];
__device__ __forceinline__ unsigned key16(int tok,int level){
    return ((unsigned(tok)+1u)<<3)|unsigned(level);
}

extern "C" int reset_policy(cudaStream_t s){
 Policy *p; cudaError_t e=cudaGetSymbolAddress((void**)&p,pol);
 if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(p,0,sizeof(Policy),s);
 if(e!=cudaSuccess)return e;
 void* q=nullptr;
 e=cudaGetSymbolAddress(&q,single14);
 if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(q,0,sizeof(single14),s);
 if(e!=cudaSuccess)return e;
 e=cudaGetSymbolAddress(&q,witness16);
 if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(q,0,sizeof(witness16),s);
 if(e!=cudaSuccess)return e;
 e=cudaGetSymbolAddress(&q,prefill19);
 if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(q,0,sizeof(prefill19),s);
 if(e!=cudaSuccess)return e;
 e=cudaGetSymbolAddress(&q,bridge20);
 return e==cudaSuccess?cudaMemsetAsync(q,0,sizeof(bridge20),s):e;
}
// This lean kernel has no trace buffers. Fail explicitly on requests for telemetry.
extern "C" int get_policy(void*,int,cudaStream_t){return cudaErrorNotSupported;}
extern "C" int get_shadow(void*,int,cudaStream_t){return cudaErrorNotSupported;}
struct Node {
    int path[8];
    int parent, depth, token, candidate, children, ordinal;
    int unused[2];
};
static_assert(sizeof(Node)==16*sizeof(int));
#include "h10state.inc"

__device__ __forceinline__ unsigned extend(unsigned key,int tok){
 key=(key^(unsigned(tok)+1u))*16777619u;
 return key^(key>>16);
}
__device__ __forceinline__ void learn_token(int tok){
 unsigned key=2166136261u;
 #pragma unroll
 for(int k=0;k<8;k++){
   if(k<pol.seen){
     key=extend(key,pol.prev[k]);
     if(k%2){
       Entry &slot=pol.hist[key&32767];
       int n=slot.run&&slot.key==key&&slot.next==tok?min(slot.run+1,8):1;
       slot={key,tok,n};
     }
   }
 }
 #pragma unroll
 for(int q=7;q>0;q--)pol.prev[q]=pol.prev[q-1];
 pol.prev[0]=tok;pol.seen=min(pol.seen+1,8);
}
// One lookup per suffix length on lanes 0..3, longest match wins.
__device__ __forceinline__ void context(const Node* tree,int u,int d,int lane,int& pred,float& z){
 int len=2*(lane+1);
 Entry e{};
 if(lane<4 && len<=d+pol.seen){
    unsigned key=2166136261u;
    #pragma unroll
    for(int k=0;k<8;k++)if(k<len){
       int t=k<d?tree[tree[u].path[d-k]].token:pol.prev[k-d];
       key=extend(key,t);
    }
    e=pol.hist[key&32767];
    if(e.key!=key)e.run=0;
 }
 unsigned mask=__ballot_sync(0xffff,e.run>0);
 int best=mask?31-__clz(mask):0;
 pred=__shfl_sync(0xffff,e.next,best,16);
 int run=__shfl_sync(0xffff,e.run,best,16);
 if(!mask)pred=-1;
 z=(best==3?3.5f:best==2?2.3f:best==1?1.1f:.25f)*(run>=2?1.65f:1.f);
 if(!mask)z=0;
}
// Runtime selector, changed only between requests. The captured function
// always has 128 threads. For the compact path only warp zero proceeds.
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

__device__ __constant__ int variant12;
__device__ __forceinline__ bool unigram15(){
    return variant12>=10 && (variant12<16 || (variant12&1));
}

extern "C" int config12(int variant){
    if(variant<0 || variant>71)return cudaErrorInvalidValue;
    constexpr int bases20[8]={40,24,40,24,50,52,50,52};
    int host20=0;
    if(variant>=64){
        host20=(variant&2)?2:1;
        variant=bases20[variant-64];
    }
    cudaError_t r20=cudaMemcpyToSymbol(mode20,&host20,sizeof(int));
    if(r20!=cudaSuccess)return r20;
    constexpr int mapping[16][2]={
        {40,1},{24,1},{40,2},{24,2},{40,3},{24,3},{30,2},{30,3},
        {46,2},{46,3},{40,4},{24,4},{26,2},{26,3},{3,2},{3,3}};
    int host19=0;
    if(variant>=48){host19=mapping[variant-48][1];variant=mapping[variant-48][0];}
    cudaError_t rc=cudaMemcpyToSymbol(rule19,&host19,sizeof(int));
    if(rc!=cudaSuccess)return rc;
    return cudaMemcpyToSymbol(variant12,&variant,sizeof(variant));
}
__device__ __forceinline__ void choose12(float alt,int other,float& value,int& index) {
    if(alt>value || (alt==value && other<index)) {value=alt;index=other;}
}

// Slots are banked over the lanes. In each bank one lane owns two nodes
// separated by 16 lanes. Invalid selected entries stay -1. 32×4 = 128.
// Request-private coefficients. Only applicable to one local greedy request.
struct Online17 {
    float w[16],acc[16],X[7][16][16],p[7][16];
    int token[7][16],steps,total;
};
__device__ Online17 a17;
__device__ int recent17[248320];
__device__ __constant__ int variant17;
__device__ __constant__ float ff17[545];
extern "C" int config17(int v,const float* weights,cudaStream_t stream){
    if(v<0 || v>3 || !weights)return cudaErrorInvalidValue;
    auto err=cudaMemcpyToSymbol(variant17,&v,sizeof(v));if(err)return err;
    err=cudaMemcpyToSymbol(ff17,weights,sizeof(ff17));if(err)return err;
    void* a;err=cudaGetSymbolAddress(&a,a17);if(err)return err;
    err=cudaMemsetAsync(a,0,sizeof(a17),stream);if(err)return err;
    if(v>=2){err=cudaGetSymbolAddress(&a,recent17);if(err)return err;
        err=cudaMemsetAsync(a,0,sizeof(recent17),stream);}
    return err;
}
// H18 restores only the validated parameter prefix. No token IDs, paths or prompts.
#include <stddef.h>
static_assert(offsetof(Online17,acc)==16*sizeof(float));
static_assert(offsetof(Online17,X)==32*sizeof(float));
extern "C" int load18(const float *host,cudaStream_t stream){
    void *state=nullptr;
    auto e=cudaGetSymbolAddress(&state,a17);
    if(e!=cudaSuccess)return e;
    return cudaMemcpyAsync(state,host,32*sizeof(float),cudaMemcpyHostToDevice,stream);
}

extern "C" int read17(void *host){
    return cudaMemcpyFromSymbol(host,a17,32*sizeof(float));
}
__device__ __forceinline__ float clip17(float x,float low,float high){
    return fminf(high,fmaxf(low,x));
}
#include "learner.inc"
#include "council.inc"
__device__ __forceinline__ float prob17(int u,int i,int level,int branch,int parentCol,int ordinal,
        int id,bool injected17,float unaryScore,float unaryFirst,float edgeScore,float highScore,
        float factor,float p,float z,bool suggested,bool reuse,bool replacedParent,float mass,int match17,int bin17,float equalParent17,const Node *tree,int ageFork,float rowDelta){
    float best=p,second=-1.f;
    float entropy=-p*__logf(fmaxf(p,1.e-14f));
    #pragma unroll
    for(int q=8;q;q>>=1){
        float a=__shfl_xor_sync(0xffff,best,q,16),b=__shfl_xor_sync(0xffff,second,q,16);
        second=fmaxf(fminf(a,best),fmaxf(b,second));best=fmaxf(best,a);
        entropy+=__shfl_xor_sync(0xffff,entropy,q,16);
    }
    const int first=__ffs(__ballot_sync(0xffff,p==best))-1;
    float prior=__logf(fmaxf(1.e-14f,p*factor));
    float F[16]={1.f,clip17(prior/6.f,-2.f,0.f),p,best,float(first==i),
        injected17?0.f:clip17(.3f*(edgeScore-unaryScore),-3.f,3.f),
        injected17?0.f:clip17(.25f*(unaryScore-unaryFirst),-3.f,0.f),
        clip17((highScore-16.f)*.2f,-2.f,2.f),float(suggested),float(injected17),level/6.f,
        float(branch),float(parentCol!=0),float(i==0),factor,float(reuse)};
    float y=prior;
    if(variant17&2){
        int last=recent17[id],age=last?a17.total-last:100000;
        float g[32]={F[1],p,best,second,.5f*entropy,F[4],F[5],F[6],F[7],
            .3f*z,F[8],F[9],F[10],float(level==0),F[11],F[12],ordinal*.25f,
            float(replacedParent),F[15],0.f,float(last!=0),float(age<=24),float(age<=384),
            0.f,F[13],factor,mass,0.f,0,0,0,0};
        g[19]=match17*.125f;g[23]=equalParent17;g[27]=bin17/3.f;
        float a[16];
        #pragma unroll
        for(int j=0;j<16;j++)a[j]=ff17[512+j];
        #pragma unroll
        for(int k=0;k<28;k++){
            #pragma unroll
            for(int j=0;j<16;j++)a[j]=fmaf(g[k],ff17[16*k+j],a[j]);
        }
        y+=ff17[544];
        #pragma unroll
        for(int j=0;j<16;j++)y=fmaf(fmaxf(a[j],0.f),ff17[528+j],y);
    }
    float pathAdjust=0.f;
    if(mask19&40)pathAdjust=adjust19(u,i,level,branch,id,injected17,ordinal,replacedParent,factor,z,p,best,second,entropy,parentCol,highScore,F[5],F[6],F[8],tree,ageFork,rowDelta);
    if(members){beforeMix[u][i]=y+pathAdjust;if(!i)outside[u]=fmaxf(1.e-7f,1.f-factor);}
    if(variant17&1){
        #pragma unroll
        for(int j=0;j<16;j++){
            y=fmaf(state19[action19(phase19[u])].w[j],F[j],y);
            a17.X[u][j][i]=F[j];
        }
    }
    if(mask19&40)y+=pathAdjust;
    float e=__expf(clip17(y,-40.f,15.f)),den=e;
    #pragma unroll
    for(int q=8;q;q>>=1)den+=__shfl_xor_sync(0xffff,den,q,16);
    float post=e/(den+fmaxf(1.e-7f,1.f-factor));
    if(variant17&1){a17.p[u][i]=post;a17.token[u][i]=id;}
    return post;
}
__device__ __forceinline__ void update17(const int *target,const int *tokens,const int *path,const int *out,int n){
    int i=threadIdx.x;
    if((variant17&1)&&!members)update19(target,path,n);
    if(!i){
        if(variant17&2){
            if(!a17.total)recent17[tokens[0]]=++a17.total;
            for(int j=0;j<n;j++)if(unsigned(out[j])<248320)recent17[out[j]]=++a17.total;
        }
        ++a17.steps;
    }
}

// A warp-wide tie is resolved by the original lowest flattened index.
__device__ __forceinline__ void build12(Node *output,const int *ids,const float *score,
                                         const float *unary,int *draft,int variant,const int *anchor){
    int i=threadIdx.x;
    __shared__ Node tree[8];
    __shared__ int depth[8], col[8], num[8], side[8],injected[8];
    __shared__ float mass[8];
    __shared__ int ageFork[8];
    #include "parameters.inc"
    const int limit=variant==2?5:((variant==3||variant==4||variant==7)?7:width);
    const bool mod_edge=variant==3 || variant==6;
    const float smooth=variant12<18||variant12>=22?.20f:(variant12<20?.12f:.16f);
    const bool calibrated=(variant12>=16 && variant12<22) || variant12==26 || variant12==27 || variant12==34 || variant12==35 || variant12>=46;
    const bool use16=variant12>=22;
    const float bonus16=(variant12==24 || variant12==25)?4.f:6.f;
    uint2 witness=make_uint2(0,0);
    const bool fallback18=variant12>=40;
    const bool single18=variant12==42||variant12==43;
    const bool two17=variant12>=36 && !single18;
    const bool adjacent17=variant12==32||variant12==33;
    const int count17=two17?16:8;
    if(use16 && i<count17)witness=witness16[i];
    const bool mod_inject=variant==3 || variant==5 || variant==7;
    if(i<8){
        num[i]=0;tree[i].children=0;
    }
    if(!i) {
        ageFork[0]=0;phase19[0]=(mask19&4)?advance19(root19,*anchor):0;
        side[0]=0;depth[0]=0;col[0]=0;mass[0]=1;
        tree[0].parent=-1;
        tree[0].depth=tree[0].ordinal=tree[0].candidate=0;
        tree[0].path[0]=0;
    }
    __syncwarp();
    float f0=-1,f1=-1,f2=-1,f3=-1;
    #pragma unroll 1
    for(int node=1;node<8;node++){
        int u=node-1;
        float own=-1.f;
        if(i<16){
            int level=depth[u],pred;
            float z;
            int backup=unigram15()?predict14(tree,u,level):-1;
            int hint=-1,hintlen=0,prevlen=0;
            if(rule19)context19(tree,u,level,i,pred,z,prevlen,hint,hintlen);
            else if(option13&4)context13(tree,u,level,i,pred,z);
            else context(tree,u,level,i,pred,z);
            bool once=pred<0&&backup>=0;
            if(once){pred=backup;z=.75f;prevlen=1;}
            bool reuse=false,shifted17=false,stale18=false;
            if(use16){
                unsigned key=key16(level?tree[u].token:pol.prev[0],level);
                unsigned matching=__ballot_sync(0xffff,witness.x==key);
                if(variant12>=30){
                    // The lane owning the current key remains the only writer to its slot.
                    bool hit=(witness.x>>3)==(key>>3);
                    int off=abs(int(witness.x&7)-level);
                    bool past=(witness.x&7u)==7u;
                    unsigned nearby=__ballot_sync(0xffff,hit&&!past&&(!adjacent17 || off==1));
                    if(fallback18){
                        unsigned backup18=__ballot_sync(0xffff,hit&&past);
                        if(!nearby && !matching && (single18 || z<1.1f)){
                            nearby=backup18;stale18=nearby!=0;
                        }
                    }
                    if((variant12==38||variant12==39) && ((nearby|matching)&255)){
                        nearby&=255;matching&=255;
                    }
                    shifted17=matching==0;
                    if(!matching)matching=nearby;
                }
                int from=max(0,__ffs(matching)-1);
                int recommendation=__shfl_sync(0xffff,int(witness.y),from,16);
                reuse=matching!=0;
                if(reuse)pred=recommendation;
            }
            bool from19=hint>=0 && (rule19==3?(!reuse && hintlen>prevlen):
                rule19==4?(!reuse && z<1.1f):(pred<0||pred==hint));
            float step19=.5f*float(hintlen-2);
            float gain19=rule19==3?4.f:rule19==4?2.f:3.f+step19;
            if(from19)pred=hint;
            int tok=ids[level*16+i];
            bool span=false;
            if(mode20 && level<6 && pol.seen && !from19 && !reuse && z<1.1f){
                int left=level?tree[u].token:pol.prev[0];
                int guess=suggest20(left,tok,ids+16*(level+1),i);
                if(guess>=0){pred=guess;span=true;}
            }
            bool inserted19=u&&tree[u].candidate==15&&injected[tree[u].parent]>=0;
            float edge=(mask19&2)&&inserted19?unary[level*16+i]:score[(level*16+col[u])*16+i];
            float x=edge+(tok==pred?(span?2.f:from19?gain19:reuse?(shifted17?(adjacent17?2.f:3.f):bonus16):gain*z*(side[u]?fork_gain:1.f)):0.f)+edge_scale*(edge-unary[level*16+i]);
            float high=x;
            for(int step=8;step;step/=2)
                high=fmaxf(high,__shfl_xor_sync(0xffff,high,step,16));
            unsigned present=__ballot_sync(0xffff,pred==tok);
            bool sub=(span?mode20==1:from19?true:stale18?(variant12!=44&&variant12!=45):reuse?(variant12!=28 && variant12!=29):once?variant12!=15:z>=1.1f) && !present && pred>=0;
            if(!i)injected[u]=sub?pred:-1;
            if(sub){
                float add=span?-2.f:from19?(rule19>=3?0.f:step19):stale18?-1.f:reuse?0.f:once?(variant12==14?-1.f:-2.f):fmaxf(-6.f,fminf(3.f,(mod_inject?1.05f:inject)*z-4.f));
                if(i==15)x=high+add;
                high+=fmaxf(add,0.f);
            }
            float te=side[u]?fork_temp:temp;
            // Preserve H9 math on baseline and calibration arms.
            int branch=side[u]!=0;
            float r=(sub && i==15)?0.f:fminf(2.f,fmaxf(-2.f,edge-unary[level*16+i]));
            float l=(x-high)/te;
            float base_l=l;
            if(ctl.mode>=3){
                float contrast=ctl.table[56+2*branch];
                if(calibrated){
                    float confidence=fmaxf(-1.f,fminf(0.f,__fsub_rn(__fsub_rn(high,10.f),6.f)*.25f));
                    contrast=__fadd_rn(contrast,__fmul_rn(confidence,smooth));
                }
                l=fmaf(contrast,l,l);
                float er=ctl.table[57+2*branch]; if(mod_edge && !branch)er-=.05f;
                l=fmaf(er,r,l);
            }
            float w=__expf(l);
            float sum=w;
            for(int step=8;step;step/=2)sum+=__shfl_xor_sync(0xffff,sum,step,16);

            int bin17=0;float factor=branch?fork_decay:decay;
            if(ctl.mode || ctl.diag){
                // Keep coverage buckets fixed across ranking arms, including the
                // rare case where suffix substitution removes the old maximum.
                float denominator=sum;
                if(ctl.mode>=3){
                    denominator=__expf(base_l);
                    for(int step=8;step;step/=2)
                        denominator+=__shfl_xor_sync(0xffff,denominator,step,16);
                }
                int bin=(denominator<1.f/.35f)+(denominator<1.f/.6f)+(denominator<1.f/.85f);
                bin17=bin;int cell=level*8+branch*4+bin;
                if(ctl.mode)factor=ctl.table[cell];
                if(ctl.diag){
                    if(!i)frame.bucket[u]=cell;
                    frame.proposed[u][i]=(sub && i==15)?pred:tok;
                    frame.logits[u][i]=base_l;
                    frame.residual[u][i]=r;
                }
            }
            own=mass[u]*factor*w/fmaxf(sum,1.e-30f);
            if(variant17 && variant12==38){
                bool ins=sub&&i==15;
                int id17=ins?pred:tok;
                int match=z>=3.5f?8:z>=2.3f?6:z>=1.1f?4:z>0?2:0;
                bool fromInsert=u && tree[u].candidate==15&&injected[tree[u].parent]>=0;
                own=mass[u]*prob17(u,i,level,branch,col[u],tree[u].ordinal,id17,ins,
                      unary[level*16+i],unary[level*16],edge,high,factor,w/sum,z,
                      pred==id17,reuse,fromInsert,mass[u],match,bin17,float(id17==(u?tree[u].token:pol.prev[0])),tree,ageFork[u],
                      ins||!(mask19&8)?0.f:clip17(.3f*(edge-score[level*256+i]),-3,3));
            }
        }

        own=__shfl_sync(0xffffffff,own,i&15);
        if((i>>4)==(u&1)){
            if(u<2)f0=own;
            else if(u<4)f1=own;
            else if(u<6)f2=own;
            else f3=own;
        }
        float value=f0;
        int index=i;
        choose12(f1,i+32,value,index);
        choose12(f2,i+64,value,index);
        choose12(f3,i+96,value,index);
        for(int step=16;step;step/=2){
            float alt=__shfl_xor_sync(0xffffffff,value,step);
            int other=__shfl_xor_sync(0xffffffff,index,step);
            choose12(alt,other,value,index);
        }
        __syncwarp(); // publication of injected and complete prior reads
        int p=index>>4,k=index&15;
        int count=num[p]+1;
        bool exclude=count>=limit;
        if((i>>4)==(p&1) && (exclude || (i&15)==k)){
            if(p<2)f0=-1;
            else if(p<4)f1=-1;
            else if(p<6)f2=-1;
            else f3=-1;
        }
        __syncwarp();
        int d=depth[p]+1;
        if(i<d)tree[node].path[i]=tree[p].path[i];
        if(!i){
            mass[node]=value;
            bool sub=k==15 && injected[p]>=0;
            depth[node]=d;col[node]=sub?0:k;
            side[node]=side[p]||count>1;
            Node& n=tree[node];
            n.depth=d;n.parent=p;n.candidate=k;
            n.ordinal=count-1;
            num[p]=count;
            tree[p].children=count;
            n.token=sub?injected[p]:ids[(d-1)*16+k];
            phase19[node]=(mask19&4)?advance19(phase19[p],n.token):0;
            ageFork[node]=count>1?1:ageFork[p]?ageFork[p]+1:0;
            draft[node-1]=n.token;
            n.path[d]=node;
        }
        __syncwarp();
    }
    // Preserve every byte that the original builder leaves untouched.
    #pragma unroll
    for(int j=0;j<4;j++){
        int row=j*2+(i>>4), k=i&15;
        bool used=k<=depth[row] || (k>=8 && k<=13 && (row || k!=10));
        if(used)((int*)output)[32*j+i]=((int*)tree)[32*j+i];
    }
}

__global__ void build(Node *tree,const int *ids,const float *score,const float *unary,int *draft,const int *anchor) {
    int arm=(ctl.mode==3 && !ctl.diag)?variant12:0;
    if(arm>=10)arm=arm==11?7:(arm==12?4:(arm==13?1:3));
    if(arm>=1 && arm<=7){
        __shared__ int local_ids[112];
        __shared__ float local_unary[112],local_score[1792];
        if(option13&2){
            int i=threadIdx.x;
            if(i<112){
                local_ids[i]=ids[i];
                local_unary[i]=unary[i];
            }
            #pragma unroll
            for(int q=0;q<14;q++)local_score[i+128*q]=score[i+128*q];
            __syncthreads();
            ids=local_ids; unary=local_unary;score=local_score;
        }
        if(threadIdx.x<32)build12(tree,ids,score,unary,draft,arm,anchor);
        return;
    }
    __shared__ float frontier[128];
    __shared__ int depth[8], col[8], num[8];
    __shared__ float mass[8];
    __shared__ int choice[4];
    int i=threadIdx.x, lane=i%32;
    __shared__ int side[8],injected[8];
    #include "parameters.inc"

    if(ctl.diag && i<112)frame.raw[i/16][i%16]=ids[i];
    frontier[i]=-1;
    if(i<8) {
        num[i]=0;
        tree[i].children=0;
    }
    if(i==0) {
        side[0]=0;depth[0]=0; col[0]=0; mass[0]=1;
        tree[0].parent=-1;
        tree[0].depth=tree[0].ordinal=tree[0].candidate=0;
        tree[0].path[0]=0;
    }
    __syncthreads();
    #pragma unroll 1
    for(int node=1;node<8;node++) {
        int u=node-1;
        if(i<16){
            int level=depth[u],pred;
            float z;
            context(tree,u,level,i,pred,z);
            int tok=ids[level*16+i];
            float edge=score[(level*16+col[u])*16+i];
            float x=edge+(tok==pred?gain*z*(side[u]?fork_gain:1.f):0.f)+edge_scale*(edge-unary[level*16+i]);
            float high=x;
            for(int step=8;step;step/=2)
                high=fmaxf(high,__shfl_xor_sync(0xffff,high,step,16));
            unsigned present=__ballot_sync(0xffff,pred==tok);
            bool sub=inject>0 && z>=1.1f && !present && pred>=0;
            if(!i)injected[u]=sub?pred:-1;
            if(sub){
                float add=fmaxf(-6.f,fminf(3.f,(arm==8?1.05f:inject)*z-4.f));
                if(i==15)x=high+add;
                high+=fmaxf(add,0.f);
            }
            float te=side[u]?fork_temp:temp;
            // Preserve H9 math on baseline and calibration arms.
            int branch=side[u]!=0;
            float r=(sub && i==15)?0.f:fminf(2.f,fmaxf(-2.f,edge-unary[level*16+i]));
            float l=(x-high)/te;
            float base_l=l;
            if(ctl.mode>=3){
                l=fmaf(ctl.table[56+2*branch],l,l);
                float er=ctl.table[57+2*branch]; if(arm==8 && !branch)er-=.05f;
                l=fmaf(er,r,l);
            }
            float w=__expf(l);
            float sum=w;
            for(int step=8;step;step/=2)sum+=__shfl_xor_sync(0xffff,sum,step,16);

            float factor=branch?fork_decay:decay;
            if(ctl.mode || ctl.diag){
                // Keep coverage buckets fixed across ranking arms, including the
                // rare case where suffix substitution removes the old maximum.
                float denominator=sum;
                if(ctl.mode>=3){
                    denominator=__expf(base_l);
                    for(int step=8;step;step/=2)
                        denominator+=__shfl_xor_sync(0xffff,denominator,step,16);
                }
                int bin=(denominator<1.f/.35f)+(denominator<1.f/.6f)+(denominator<1.f/.85f);
                int cell=level*8+branch*4+bin;
                if(ctl.mode)factor=ctl.table[cell];
                if(ctl.diag){
                    if(!i)frame.bucket[u]=cell;
                    frame.proposed[u][i]=(sub && i==15)?pred:tok;
                    frame.logits[u][i]=base_l;
                    frame.residual[u][i]=r;
                }
            }
            frontier[u*16+i]=mass[u]*factor*w/fmaxf(sum,1.e-30f);
        }
        __syncthreads();
        float value=num[i/16]<(arm>=8?7:width)?frontier[i]:-1.f;
        int index=i;
        for(int step=16;step;step/=2) {
            float alt=__shfl_xor_sync(0xffffffff,value,step);
            int other=__shfl_xor_sync(0xffffffff,index,step);
            if(alt>value || (alt==value && other<index)) {value=alt;index=other;}
        }
        if(lane==0)choice[i/32]=value<0?-1:index;
        __syncthreads();
        if(!i) {
            int best=-1;
            for(int w=0;w<4;w++) {
                int c=choice[w];
                if(c>=0 && (best<0 || frontier[c]>frontier[best]))best=c;
            }
            int p=best/16, d=depth[p]+1, k=best%16;
            mass[node]=frontier[best];
            frontier[best]=-1;
            bool sub=k==15 && injected[p]>=0;
            depth[node]=d; col[node]=sub?0:k;
            side[node]=side[p]||num[p]>0;
            Node& n=tree[node];
            n.depth=d; n.parent=p; n.candidate=k;
            n.ordinal=num[p]++;
            tree[p].children=num[p];
            n.token=sub?injected[p]:ids[(d-1)*16+k];
            draft[node-1]=n.token;
            for(int l=0;l<d;l++)n.path[l]=tree[p].path[l];
            n.path[d]=node;
        }
        __syncthreads();
    }
}

// The verifier examines every child of the current parent. Only target argmax
// tokens can leave the kernel. The last one becomes the next root.
__global__ void verify(const Node *tree,const int *target,const int *tokens,
                       int *path,int *out,int *count,int *stats) {
    if(!threadIdx.x){
    int node=0,n=0,side=0,max_width=0,max_depth=0;
    for(int j=0;j<8;j++){
        path[j]=j;out[j]=-1;
        if(j && tree[j].token!=tokens[j])stats[0]++;
        max_width=max(max_width,tree[j].children);
        max_depth=max(max_depth,tree[j].depth);
    }
    for(int i=0;i<8;i++) {
        path[n]=node;
        out[n++]=target[node];
        int child=-1;
        for(int j=node+1;j<8;j++)
            if(tree[j].parent==node && tokens[j]==target[node])child=j;
        if(child<0)break;
        node=child;
        side+=tree[node].ordinal!=0;
    }
    count[0]=n;
    stats[1]++;
    stats[2]+=n-1;
    stats[3]+=side;
    stats[4]+=side>0;
    stats[5]+=max_width>1;
    stats[6]+=max_depth;
    stats[7+min(max_width,4)]++; // bucket 4 includes widths 4..7, no overlap with count bins.
    stats[12+n-1]++;
    if(mode20)commit20(tokens[0],out,n);
    if(!(option13&1) && !unigram15()){
        if(!pol.seen)learn_token(tokens[0]);
        for(int j=0;j<n;j++)learn_token(out[j]);
    }
    }
    if(variant12>=22){
        __syncwarp();
        int i=threadIdx.x;
        if(i<8){
            uint2 pair=make_uint2(0,0);
            int level=tree[i].depth-*count;
            bool rejected=level>=0;
            if(variant12>=40 && level<0 && unsigned(tree[i].depth)<8u)
                rejected=path[tree[i].depth]!=i;
            if(i && rejected && unsigned(tree[i].token)<248320u && unsigned(target[i])<248320u)
                pair=make_uint2(key16(tree[i].token,level>=0?level:7),unsigned(target[i]));
            if(variant12>=36 && variant12!=42 && variant12!=43){
                // Lane i is the sole reader and writer of i and i+8. Origin
                // slots never move within the half-window, retaining tie order.
                uint2 old=witness16[i];
                unsigned step=unsigned(*count);
                if(variant12>=40){
                    if(old.x)old.x|=7u;
                }else if((old.x&7u)>=step)old.x-=step;
                else old=make_uint2(0,0);
                witness16[i+8]=old;
            }
            witness16[i]=pair;
        }
    }
    if(unigram15()){
        __syncwarp();
        learn14(tokens,out,*count);
        __syncwarp();
        if(!(option13&1)&&!threadIdx.x){
           if(!pol.seen)learn_token(tokens[0]);
           for(int j=0;j<*count;j++)learn_token(out[j]);
        }
    }
    if(option13&1){
        __syncwarp();
        learn13(tokens,out,*count);
    }
    if(variant17 && variant12==38){
        __syncwarp();
        update17(target,tokens,path,out,*count);
    }
    if(ctl.diag){
        __syncwarp();
        record10(tree,target,path,*count);
    }
}

#include "h10feedback.inc"
struct State {
    int64_t src,dst,offsets,cols,stride,bytes,mode;
};
template<typename T>
__device__ void transfer(const State& a, int col,int i,int j) {
    auto index=reinterpret_cast<const int64_t*>(a.offsets);
    int64_t to=index[i], from=a.mode==2?j*a.cols:index[j];
    if(to<0 || from<0 || (j==i && a.mode!=2))return;
    int64_t c=col*a.stride;
    reinterpret_cast<T*>(a.dst)[to+c]=reinterpret_cast<const T*>(a.src)[from+c];
}
// The path is strictly increasing. A thread can compact its own column in
// ascending depth without ever clobbering a future read.
__global__ void compact(const State *states,const int *path,const int *count) {
    const State& a=states[blockIdx.y];
    int col=blockIdx.x*blockDim.x+threadIdx.x;
    if(col>=a.cols)return;
    int n=count[0];
    for(int i=a.mode==1?n-1:0;i<n;i++) {
        int j=path[i];
        if(a.bytes==4)transfer<uint32_t>(a,col,i,j);
        if(a.bytes==2)transfer<uint16_t>(a,col,i,j);
        if(a.bytes==1)transfer<uint8_t>(a,col,i,j);
        if(a.bytes==8)transfer<uint64_t>(a,col,i,j);
    }
}
}
using namespace sm75tree;
extern "C" int propose_tree(Node *tree,const int *ids,const float *scores,const float *unary,int *draft,cudaStream_t stream,const int *anchor){
    build<<<1,128,0,stream>>>(tree,ids,scores,unary,draft,anchor);
    return cudaPeekAtLastError();
}
extern "C" int walk_tree(const Node *tree,const int *target,const int *tokens,int *path,int *out,
                         int *count,int *stats,cudaStream_t stream){
    verify<<<1,32,0,stream>>>(tree,target,tokens,path,out,count,stats);
    compete<<<1,512,0,stream>>>(target,path,count);
    return cudaPeekAtLastError();
}
extern "C" int commit_tree(const State *states,int rows,int cols,const int *path,
                            const int *count,cudaStream_t stream){
    compact<<<dim3((cols+255)/256,rows),256,0,stream>>>(states,path,count);
    return cudaPeekAtLastError();
}
