// Best-first seven-edge DFlash2 lattice, following Seppia #107.
// Topological order permits direct parent loads from the eight GDN state slots.
#include <cuda_runtime.h>
#include <stdint.h>
#include <cmath>

namespace sm75tree {
// GPU-resident online calibration for one active request. No token IDs in the trace.
struct Policy {
 int windows, mode, ids[112], bins[112], hits[7][20], trials[7][20];
 unsigned long long last_ns;
};
static __device__ Policy pol;
constexpr int LIMIT=65536;
struct Obs {int mode,accepted,side,rootwidth,maxdepth,available,missType,rootHit,primary,rootPresent,elapsed_us,acceptedSideMask;};
static_assert(sizeof(Obs)==48);
static __device__ Obs obs[LIMIT];
extern "C" int reset_policy(cudaStream_t s){
 Policy *p; cudaError_t e=cudaGetSymbolAddress((void**)&p,pol);
 if(e!=cudaSuccess)return e;
 return cudaMemsetAsync(p,0,sizeof(Policy),s);
}
extern "C" int get_policy(Obs *p,int n,cudaStream_t s){
 if(n<0||n>LIMIT)return -1;
 return cudaMemcpyFromSymbolAsync(p,obs,n*sizeof(Obs),0,cudaMemcpyDeviceToHost,s);
}
struct Node {
    int path[8];
    int parent, depth, token, candidate, children, ordinal;
    int unused[2];
};
static_assert(sizeof(Node)==16*sizeof(int));

constexpr int NPOL=14;
struct Candidate {
 Node nodes[8];
 int cursor,num;
};
static __device__ Candidate pending[8][NPOL];
static __device__ unsigned char result[LIMIT][NPOL];
extern "C" int get_shadow(unsigned char *p,int n,cudaStream_t s){
 if(n<0||n>LIMIT)return -1;
 return cudaMemcpyFromSymbolAsync(p,result,n*NPOL,0,cudaMemcpyDeviceToHost,s);
}
__global__ void build(Node *tree,const int *ids,const float *score,int *draft) {
    __shared__ float frontier[128];
    __shared__ int depth[8], col[8], num[8];
    __shared__ float mass[8];
    __shared__ int choice[4];
    int i=threadIdx.x, lane=i%32;
    int window=pol.windows;
    // Two opposite sequences per eight blocks to limit phase bias.
    int variant=blockIdx.x;
    Candidate &c=pending[window&7][variant];
    if(variant>0)tree=c.nodes;
    if(i==0){ c.cursor=0;c.num=0; }
    int block=(window/64)&7;
    bool calibrated=variant==1;
    float temp=variant==2?0.80f:variant==3?1.00f:variant==4?1.50f:variant==5?1.75f:1.25f;
    float decay=variant==6?0.75f:variant==7?0.85f:variant==8?1.0f:0.95f;
    int width=variant==9?2:variant==10?6:4;
    if(!variant&&i==0)pol.mode=calibrated;
    if(!variant&&i<112)pol.ids[i]=ids[i];
    frontier[i]=-1;
    if(i<8) {
        num[i]=0;
        tree[i].children=0;
    }
    if(i==0) {
        depth[0]=0; col[0]=0; mass[0]=1;
        tree[0].parent=-1;
        tree[0].depth=tree[0].ordinal=tree[0].candidate=0;
        tree[0].path[0]=0;
    }
    __syncthreads();
    #pragma unroll 1
    for(int node=1;node<8;node++) {
        int u=node-1;
        if(i<16){
            float x=score[(depth[u]*16+col[u])*16+i];
            float high=x;
            for(int step=8;step;step/=2)
                high=fmaxf(high,__shfl_xor_sync(0xffff,high,step,16));
            float te=variant==11?(u==0?1.60f:1.05f):variant==12?(u==0?1.00f:1.55f):temp;
            float w=__expf((x-high)/te);
            float sum=w;
            for(int step=8;step;step/=2)sum+=__shfl_xor_sync(0xffff,sum,step,16);
            float prob=w/fmaxf(sum,1e-30f);
            int bin=min(int(prob*20),19);
            if(!variant)pol.bins[u*16+i]=bin;
            float old=mass[u]*decay*w/fmaxf(sum,1e-30f);
            if(calibrated){
                // Learned chance given edge probability AND depth. Smoothed prior
                // keeps local ordering even when many candidates share a bin.
                int h=pol.hits[depth[u]][bin], n=pol.trials[depth[u]][bin];
                float empirical=(h+48.f*0.95f*prob)/(n+48.f);
                float rate=fminf(1.f,fminf(1.7f*prob,fmaxf(0.42f*prob,empirical)));
                frontier[u*16+i]=mass[u]*(0.8f*rate+0.2f*0.95f*prob);
            }else frontier[u*16+i]=old;
        }
        __syncthreads();
        float value=num[i/16]<width?frontier[i]:-1.f;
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
            depth[node]=d; col[node]=k;
            Node& n=tree[node];
            n.depth=d; n.parent=p; n.candidate=k;
            n.ordinal=num[p]++;
            tree[p].children=num[p];
            n.token=ids[(d-1)*16+k];
            if(!variant)draft[node-1]=n.token;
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
    stats[7+max_width]++;
    stats[12+n-1]++;
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    int present=0,rootPresent=0,primary=0,sideMask=0;
    for(int j=0;j<16;j++)rootPresent|=(pol.ids[j]==target[0]);
    if(n<=7)for(int j=0;j<16;j++)present|=(pol.ids[(n-1)*16+j]==target[node]);
    for(int j=1;j<n;j++){
      int rank=tree[path[j]].ordinal;
      if(rank)sideMask|=1<<(j-1);
      if(!sideMask)primary++;
    }
    int w=pol.windows++;
    if(w<LIMIT)obs[w]={pol.mode,n-1,side,tree[0].children,max_depth,present,n==8?0:(present?1:2),n>1,primary,rootPresent,
                       w?int((now-pol.last_ns)/1000):0,sideMask};
    pol.last_ns=now;
    }
    __syncwarp();
    // Evaluate each proposed tree against the SAME real continuation.
    // Once a tree has reached a mismatch, all subsequent data are ignored.
    // No target-side decisions are altered and IDs never leave device memory.
    int wNow=pol.windows-1;
    if(threadIdx.x<NPOL){
      int arm=threadIdx.x;
      for(int lag=0;lag<=6&&lag<=wNow;lag++){
        int origin=wNow-lag;
        Candidate &c=pending[origin&7][arm];
        if(c.cursor<0)continue;
        if(!arm){
            c.cursor=-1;
            if(origin<LIMIT)result[origin][arm]=count[0]-1;
            continue;
        }
        int cur=c.cursor, length=c.num;
        for(int q=0;q<count[0];q++){
            int next=-1;
            for(int j=cur+1;j<8;j++){
                if(c.nodes[j].parent==cur&&c.nodes[j].token==out[q])next=j;
            }
            if(next<0){cur=-1;break;}
            cur=next;
            if(++length==7){cur=-1;break;}
        }
        c.cursor=cur;c.num=length;
        if(origin<LIMIT)result[origin][arm]=cur<0?length:255;
      }
    }
    // Learning is restricted to prefixes actually visited by the verifier.
    // The 8th node has no evaluated children, even if it is shallow.
    int j=threadIdx.x%16;
    for(int pos=threadIdx.x/16;pos<min(count[0],7);pos+=2){
        int u=path[pos];
        if(u>=7)continue;
        int b=pol.bins[u*16+j];
        atomicAdd(&pol.trials[pos][b],1);
        if(pol.ids[pos*16+j]==target[u])atomicAdd(&pol.hits[pos][b],1);
    }
}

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
extern "C" int propose_tree(Node *tree,const int *ids,const float *scores,int *draft,cudaStream_t stream){
    build<<<NPOL,128,0,stream>>>(tree,ids,scores,draft);
    return cudaPeekAtLastError();
}
extern "C" int walk_tree(const Node *tree,const int *target,const int *tokens,int *path,int *out,
                         int *count,int *stats,cudaStream_t stream){
    verify<<<1,32,0,stream>>>(tree,target,tokens,path,out,count,stats);
    return cudaPeekAtLastError();
}
extern "C" int commit_tree(const State *states,int rows,int cols,const int *path,
                            const int *count,cudaStream_t stream){
    compact<<<dim3((cols+255)/256,rows),256,0,stream>>>(states,path,count);
    return cudaPeekAtLastError();
}
