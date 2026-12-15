// Best-first seven-edge DFlash2 lattice, following Seppia #107.
// Topological order permits direct parent loads from the eight GDN state slots.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>
#include <cmath>

namespace sm75d3 {
// Fixed D3 stage. Same K7 selection and confirmed path as the laboratory setting.
// The token histogram and speculative vocabulary are isolated to one active request.
constexpr int AUX=32;
struct Settings { float table[60]; };
struct Feedback {
    int latest[AUX],cursor;
    unsigned char speculative[124160];
};
static __device__ Settings ctl;
static __device__ Feedback fb;
static_assert(sizeof(Settings)==240);
extern "C" int d3_stage(){return 3;}
extern "C" int d3_setup(const float *settings){
    return cudaMemcpyToSymbol(ctl,settings,sizeof(ctl));
}
struct Entry { unsigned key; int next; int run; };
struct Policy {
 Entry hist[32768];
 int prev[8], seen;
};
static __device__ Policy pol;
extern "C" int reset_policy(cudaStream_t s){
 Policy *p; cudaError_t e=cudaGetSymbolAddress((void**)&p,pol);
 if(e!=cudaSuccess)return e;
 e=cudaMemsetAsync(p,0,sizeof(Policy),s);
 if(e!=cudaSuccess)return e;
 Feedback *f;
 e=cudaGetSymbolAddress((void**)&f,fb);
 return e==cudaSuccess ? cudaMemsetAsync(f,0,sizeof(Feedback),s) : e;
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
__global__ void build(Node *tree,const int *ids,const float *score,const float *unary,int *draft) {
    __shared__ float frontier[128];
    __shared__ int depth[8], col[8], num[8];
    __shared__ float mass[8];
    __shared__ int choice[4];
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
            float edge=score[(level*16+col[u])*16+i];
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
            // Match the D3 residual logits and coverage bins, including original
            // H9 handling of a suffix candidate replacing index fifteen.
            int branch=side[u]!=0;
            float r=(sub && i==15)?0.f:fminf(2.f,fmaxf(-2.f,edge-unary[level*16+i]));
            float l=(x-high)/te;
            float base_l=l;
            l=fmaf(ctl.table[56+2*branch],l,l);
            l=fmaf(ctl.table[57+2*branch],r,l);
            float w=__expf(l);
            float sum=w;
            for(int step=8;step;step/=2)sum+=__shfl_xor_sync(0xffff,sum,step,16);
            float denominator=__expf(base_l);
            for(int step=8;step;step/=2)
                denominator+=__shfl_xor_sync(0xffff,denominator,step,16);
            int bin=(denominator<1.f/.35f)+(denominator<1.f/.6f)+(denominator<1.f/.85f);
            int cell=level*8+branch*4+bin;
            float factor=ctl.table[cell];
            frontier[u*16+i]=mass[u]*factor*w/fmaxf(sum,1.e-30f);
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
    stats[7+max_width]++;
    stats[12+n-1]++;
    if(!pol.seen)learn_token(tokens[0]);
    for(int j=0;j<n;j++)learn_token(out[j]);
    }
}

#include "d3_feedback.inc"
}
using namespace sm75d3;
extern "C" int propose_tree(Node *tree,const int *ids,const float *scores,const float *unary,int *draft,cudaStream_t stream){
    build<<<1,128,0,stream>>>(tree,ids,scores,unary,draft);
    return cudaPeekAtLastError();
}
extern "C" int walk_tree(const Node *tree,const int *target,const int *tokens,int *path,int *out,
                         int *count,int *stats,cudaStream_t stream){
    verify<<<1,32,0,stream>>>(tree,target,tokens,path,out,count,stats);
    return cudaPeekAtLastError();
}
