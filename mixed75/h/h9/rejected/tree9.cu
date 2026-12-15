// Best-first seven-edge DFlash2 lattice, following Seppia #107.
// Topological order permits direct parent loads from the eight GDN state slots.
#include <cuda_runtime.h>
#include <stdint.h>
#include <cmath>

namespace sm75tree {
// History-only variant selected on the edit set. No suffix or shadow trees.
struct Entry { unsigned key; int next; int run; };
struct Policy {
 Entry hist[32768];
 int prev[16], seen;
 int variant; int counts[12];
 Entry proof[32768];
 unsigned cost[248320];
};
static __device__ Policy pol;
extern "C" int reset_policy(cudaStream_t s){
 Policy *p; cudaError_t e=cudaGetSymbolAddress((void**)&p,pol);
 if(e!=cudaSuccess)return e;
 return cudaMemsetAsync(p,0,sizeof(Policy),s);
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
 if(pol.variant>=2) {
   unsigned key=2166136261u;
   #pragma unroll 1
   for(int k=0;k<pol.seen;k++){
     key=extend(key,pol.prev[k]);
     if(k==3||k==5||k==7||k==11||k==15){
       Entry &slot=pol.proof[key&32767];
       if(slot.run==0 || slot.key!=key)slot={key,tok,1};
       else if(slot.next!=tok)slot.run=-1;
       else if(slot.run>0)slot.run=min(slot.run+1,8);
     }
   }
 }
 for(int q=15;q>0;q--)pol.prev[q]=pol.prev[q-1];
 pol.prev[0]=tok;pol.seen=min(pol.seen+1,16);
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

__device__ __forceinline__ void choose_leaf(Node* tr,int *draft){
 // Group lanes by parent. Only the seventh leaf can change. Highest
 // specificity, support, shallowest parent, lower index, in that order.
 const int i=threadIdx.x,u=i/8,m=i%8;
 __shared__ unsigned votes[64];
 __shared__ int pred[64];
 unsigned vote=0;
 int tok=-1;
 if(u<7 && m<5){
    const int d=tr[u].depth;
    int len=m<3?4+2*m:m==3?12:16;
    if(len<=pol.seen+d && tr[u].children-(tr[7].parent==u)<4){
       unsigned key=2166136261u;
       #pragma unroll 1
       for(int a=0;a<len;a++)key=extend(key,a<d?tr[tr[u].path[d-a]].token:pol.prev[a-d]);
       Entry e=pol.proof[key&32767];
       if(e.key==key && e.run>=(len>=8?1:2)){
          bool used=false;
          for(int n=1;n<8;n++)used|=tr[n].parent==u&&tr[n].token==e.next;
          if(!used) {
            tok=e.next;
            vote=(len<<16)|(min(e.run,5)<<12)|((7-d)<<8)|(63-i);
          }
       }
    }
 }
 if(i<64){votes[i]=vote;pred[i]=tok;}
 __syncthreads();
 if(i<32){
    unsigned v=max(votes[i],votes[i+32]);
    for(int j=16;j;j/=2)v=max(v,__shfl_xor_sync(0xffffffff,v,j));
    if(i==0 && v){
        int pos=63-(v&63),p=pos/8;
        Node& x=tr[7];
        tr[x.parent].children--;
        x.parent=p;x.ordinal=tr[p].children++;x.depth=tr[p].depth+1;
        x.candidate=15;x.token=draft[6]=pred[pos];
        for(int j=0;j<x.depth;j++)x.path[j]=tr[p].path[j];
        x.path[x.depth]=7;
        pol.counts[1]++;
    }
 }
}
// Price estimate from past target routes. Number of extra routed units
// relative to the other seven positions, FP8 cost 2, NVFP4 cost 1.
// Same input IDs and static format mapping on both TP ranks.
__global__ void price(const int* tokens,const int* routes,const int* fmt) {
 int i=threadIdx.x,u=i&7,l=blockIdx.x+1;
 const int *base=routes+l*64;
 int e=base[i];
 int cost=0;
 if((unsigned)e<256){
    bool shared=false;
    for(int a=0;a<64;a++)shared|=(a/8!=i/8 && base[a]==e);
    cost=shared?0:(fmt[l*256+e]<0?2:1);
 }
 for(int j=4;j>0;j>>=1)cost+=__shfl_xor_sync(0xffffffff,cost,j,8);
 int tok=tokens[i>>3];
 if(!u && (unsigned)tok<248320)atomicAdd(&pol.cost[tok],(1u<<16)+cost);
}
__global__ void configure(int v){pol.variant=v;}
extern "C" int config9(int v,cudaStream_t st){configure<<<1,1,0,st>>>(v);return cudaPeekAtLastError();}
extern "C" int stats9(int* dest,cudaStream_t st){
 Policy *p;cudaError_t e=cudaGetSymbolAddress((void**)&p,pol);
 return e==cudaSuccess?cudaMemcpyAsync(dest,p->counts,12*sizeof(int),cudaMemcpyDeviceToDevice,st):e;
}
extern "C" int price9(int* t,int* r,int* f,cudaStream_t st){
 price<<<38,64,0,st>>>(t,r,f);return cudaPeekAtLastError();
}
__global__ void build(Node *tree,const int *ids,const float *score,const float *unary,int *draft) {
    __shared__ float frontier[128];
    __shared__ int depth[8], col[8], num[8];
    __shared__ float mass[8];
    __shared__ int choice[4];__shared__ float prices[4];
    int i=threadIdx.x, lane=i%32;
    __shared__ int side[8],injected[8];
    #include "parameters.inc"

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
            float edge=col[u]<0?unary[level*16+i]:score[(level*16+col[u])*16+i];
            if(!i && col[u]<0)pol.counts[0]++;
            float x=edge+(tok==pred?gain*z*(side[u]?fork_gain:1.f):0.f)+edge_scale*(edge-unary[level*16+i]);
            float high=x;
            for(int step=8;step;step/=2)
                high=fmaxf(high,__shfl_xor_sync(0xffff,high,step,16));
            unsigned present=__ballot_sync(0xffff,pred==tok);
            bool sub=inject>0 && z>=1.1f && !present && pred>=0;
            if(!i)injected[u]=sub?pred:-1;
            if(sub){
                float add=fmaxf(-6.f,fminf(3.f,inject*z-4.f));
                if(i==15)x=high+add;
                high+=fmaxf(add,0.f);
            }
            float te=side[u]?fork_temp:temp;
            float w=__expf((x-high)/te);
            float sum=w;
            for(int step=8;step;step/=2)sum+=__shfl_xor_sync(0xffff,sum,step,16);

            frontier[u*16+i]=mass[u]*(side[u]?fork_decay:decay)*w/fmaxf(sum,1.e-30f);
        }
        __syncthreads();
        float value=num[i/16]<width?frontier[i]:-1.f;
        if(pol.variant==3 && value>0.f && node==7){
           int p=i/16,j=i%16;
           int tok=(j==15 && injected[p]>=0)?injected[p]:ids[depth[p]*16+j];
           if((unsigned)tok<248320){
               unsigned v=pol.cost[tok],n=v>>16;
               if(n>0 && n<3800){
                  float ratio=fminf(1.f,float(v&65535)/(16.f*n));
                  // Tie-break only, never change the target routes or skip a weight.
                  value*=1.f+.08f*(.45f-ratio);
                  atomicAdd(pol.counts+2,1);
               }
           }
        }
        int index=i;
        for(int step=16;step;step/=2) {
            float alt=__shfl_xor_sync(0xffffffff,value,step);
            int other=__shfl_xor_sync(0xffffffff,index,step);
            if(alt>value || (alt==value && other<index)) {value=alt;index=other;}
        }
        if(lane==0){choice[i/32]=value<0?-1:index;prices[i/32]=value;}
        __syncthreads();
        if(!i) {
            int best=-1;
            for(int w=0;w<4;w++) {
                int c=choice[w];
                if(c>=0 && (best<0 || prices[w]>prices[best/32]))best=c;
            }
            int p=best/16, d=depth[p]+1, k=best%16;
            mass[node]=frontier[best];
            frontier[best]=-1;
            bool sub=k==15 && injected[p]>=0;
            depth[node]=d; col[node]=sub?(pol.variant>=1?-1:0):k;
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
    if(pol.variant>=2)choose_leaf(tree,draft);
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
    if(!pol.seen)learn_token(tokens[0]);
    for(int j=0;j<n;j++)learn_token(out[j]);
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
extern "C" int propose_tree(Node *tree,const int *ids,const float *scores,const float *unary,int *draft,cudaStream_t stream){
    build<<<1,128,0,stream>>>(tree,ids,scores,unary,draft);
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
