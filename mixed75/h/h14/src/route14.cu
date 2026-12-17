// Single-chunk, row-stationary prefill in a 256-row Humming view per layer.
// All physical indices below are relative to the overlapping view.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
namespace plan_helpers {
constexpr int N=256, L=40, stride=1792;
struct Row {
 int order[256], inv[256], gather[256], fill[64], chain[960];
};
static_assert(sizeof(Row)==stride*4);
__global__ void remap(int *ids,int n,const int *m) {
    for(int i=threadIdx.x;i<n;i+=blockDim.x){
        unsigned x=unsigned(ids[i]);
        if(x<256)ids[i]=m[x];
    }
}
}
using namespace plan_helpers;
extern "C" int remap14(int* ids,int n,const int* m,cudaStream_t stream){
    remap<<<1,256,0,stream>>>(ids,n,m);
    return cudaGetLastError();
}
extern "C" int plan14(const int* meta,const int* cap,const int* pre,
                      const int* pre_n,const int* seed,Row* out,int* info){
 int sum=0,miss=0;
 for(int l=0;l<L;l++){
    int n=cap[l], full=pre_n[l], off=l==39?28:0, need=full-n, extra=l==39?0:n;
    if(n<=0||n+off>N||full>N||need<=0||need>28||(l==39&&n!=228))return -1;
    const int *tab=meta+512*l;
    Row &r=out[l];
    std::fill_n(r.inv,N,-1);
    std::fill_n(r.order,N,-1);
    bool fp8[N]={},owner[N]={},seedseen[N]={};
    for(int j=0;j<full;j++){
        int e=pre[l*N+j];
        if(unsigned(e)>=N||fp8[e])return -2;
        fp8[e]=true;
    }
    for(int j=0;j<n;j++){
        int e=tab[N+j];
        if(unsigned(e)>=N||tab[e]!=j||!fp8[e])return 0;
        r.order[off+j]=e;
        r.inv[e]=off+j;
    }
    int holes=0,unused=0;
    for(int e=0;e<N;e++){
        if(tab[e]!=-1&&(unsigned(tab[e])>=unsigned(n)||tab[256+tab[e]]!=e))return 0;
        if(!fp8[e])continue;
        if(r.inv[e]<0){
            if(holes>=need)return -3;
            int pos=extra+holes;
            r.fill[holes*2]=pos;
            r.fill[holes*2+1]=e;
            r.order[pos]=e;r.inv[e]=pos;holes++;
        }
    }
    if(holes!=need)return -4;
    for(int i=0;i<N;i++){
        if(r.order[i]<0){
            while(unused<N&&fp8[unused])unused++;
            if(unused>=N)return -5;
            r.order[i]=unused;r.inv[unused++]=i;
        }
    }
    int src[N],starts[N],nodes[2*N],cnt=0,np=0,end=0;
    std::fill_n(src,N,-1);
    for(int i=0;i<N;i++){
        int dst=i;
        if(i>=off&&i<off+n){
            dst=seed[sum+i-off];
            if(unsigned(dst)>=N||!fp8[dst]||seedseen[dst])return -6;
            seedseen[dst]=true;
            int prev=r.inv[dst];
            if(prev!=i){src[i]=prev;owner[prev]=true;cnt++;}
        }
        r.gather[i]=r.inv[dst];
    }
    for(int pass=0;pass<2;pass++)for(int i=0;i<N;i++){
        if(src[i]<0||(!pass&&owner[i]))continue;
        starts[np++]=end;
        int k=i;
        nodes[end++]=k;
        while(src[k]>=0){
            int next=src[k];src[k]=-1;nodes[end++]=next;k=next;
        }
    }
    if(np+1+end>960)return -7;
    for(int i=0;i<np;i++)r.chain[i]=starts[i]+np+1;
    r.chain[np]=end+np+1;
    std::copy_n(nodes,end,r.chain+np+1);
    info[4*l]=extra;info[4*l+1]=holes;info[4*l+2]=np;info[4*l+3]=cnt;
    sum+=n;miss+=holes;
 }
 return sum==6912&&miss==256?1:-8;
}
