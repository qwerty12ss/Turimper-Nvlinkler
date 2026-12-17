// One half warp per online predictor. All ranks see the same verified path.
// No speculative child of a rejected node is a training example.
struct Expert { float w[16],acc[16],score,streak,resets,wins; };
struct Pool { float count,windows,switches,leader; Expert e[32]; };
struct Record { int start,n; Pool prefix[9]; };
static_assert(sizeof(Expert)==144 && sizeof(Pool)==4624 && sizeof(Record)==41624);
__device__ Pool live;
__device__ Record records[4];
__device__ __constant__ int members;
__device__ float beforeMix[7][16],outside[7];

__device__ __forceinline__ float reduce16(float v) {
    #pragma unroll
    for(int q=8;q;q>>=1)v+=__shfl_xor_sync(0xffffffff,v,q,16);
    return v;
}
// One block of 32 threads. Keep 5% on the static expert, plus 5% uniform.
__device__ __forceinline__ void mixPool() {
    int i=threadIdx.x;
    float vote=i<members?__expf(.8f*live.e[i].score):0.f;
    float sum=vote;
    #pragma unroll
    for(int q=16;q;q>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,q);
    float weight=.9f*vote/sum+.05f/members+(i==0?.05f:0.f), w=0;
    #pragma unroll 1
    for(int j=1;j<members;j++){
        float alpha=__shfl_sync(0xffffffff,weight,j);
        if(i<16)w=fmaf(alpha,live.e[j].w[i],w);
    }
    if(i<16)state19[0].w[i]=w;
}
__global__ void primePool(){mixPool();}
extern "C" int configPool(int n,const void *seed,cudaStream_t stream){
    if(n && (!seed || n<2 || n>32 || (n&(n-1))))return cudaErrorInvalidValue;
    auto r=cudaMemcpyToSymbol(members,&n,sizeof(n));if(r || !n)return r;
    r=cudaMemcpyToSymbol(live,seed,sizeof(Pool));if(r)return r;
    void *base=nullptr;r=cudaGetSymbolAddress(&base,records);if(r)return r;
    r=cudaMemsetAsync(base,0,sizeof(records),stream);if(r)return r;
    primePool<<<1,32,0,stream>>>();
    return cudaPeekAtLastError();
}
extern "C" int snapshotPool(void *p){return cudaMemcpyFromSymbol(p,records,sizeof(records));}
__device__ __forceinline__ void copyPool(Pool &dst,const Pool &src){
    const int i=threadIdx.x;
    // Unused columns are always zero. Keep a fixed journal stride.
    for(int j=i;j<4+36*members;j+=512)
        reinterpret_cast<float*>(&dst)[j]=reinterpret_cast<const float*>(&src)[j];
}
__global__ void compete(const int *target,const int *path,const int *count){
    const int N=members;
    if(!N)return;
    const int t=threadIdx.x,e=t>>4,i=t&15;
    const bool active=e<N;
    const int n=*count;
    Record &rec=records[(a17.steps-1)&3];
    if(!t){rec.start=start19;rec.n=n;}
    copyPool(rec.prefix[0],live);
    __shared__ float anchor, merit[32];
    const Expert &self=live.e[e];
    float w=self.w[i],acc=self.acc[i],grad=0.f,gain=0.f;
    const int donor=int(live.leader);
    const float ref=live.e[donor].w[i];
    // Rates, feature preferences and timescales are independent of request text.
    const float rate=(e==1?.2f:(.08f+.065f*((e*3)&3)))*
          ((e>1 && ((i*11+e*7+(i^e)*3)%7)<2)?.3f:1.f);
    const float memory=e==1?1.f:1.f-.002f*(1+(e%7));
    __syncthreads();
    #pragma unroll 1
    for(int pos=0;pos<n;pos++){
        int u=path[pos];
        Pool &next=rec.prefix[pos+1];
        if(u==7){
            // A leaf lacks a distribution. It must not count as another update.
            __syncthreads();
            copyPool(next,rec.prefix[pos]);
            __syncthreads();
            continue;
        }
        float logp=0,delta=0;
        if(active){
            float y=beforeMix[u][i];
            #pragma unroll
            for(int j=0;j<16;j++)
                y=fmaf(__shfl_sync(0xffffffff,w,j,16),a17.X[u][j][i],y);
            y=clip17(y,-40.f,15.f);
            float p=__expf(y);
            float den=reduce16(p)+outside[u];
            bool hit=a17.token[u][i]==target[u];
            unsigned hits=__ballot_sync(0xffffffff,hit);
            hits=(hits>>((e&1)*16))&65535;
            int k=__ffs(hits)-1;
            float yy=__shfl_sync(0xffffffff,y,max(0,k),16);
            logp=(hits?yy:__logf(outside[u]))-__logf(den);
            delta=float(i==k)-p/den;
            if(t==0)anchor=logp;
            #pragma unroll
            for(int j=0;j<16;j++)
                grad=fmaf(__shfl_sync(0xffffffff,delta,j,16),a17.X[u][i][j],grad);
        }
        __syncthreads();
        if(active){
            // All prefixes are computed from the SAME pre-window state.
            gain+=logp-anchor;
            float score=e?clip17(.97f*self.score+clip17(gain,-2.f,2.f),-6.f,6.f):0.f;
            float streak=score < -1.f?self.streak+1.f:0.f;
            bool reset=e && streak>=96.f;
            float r=grad-.002f*w;
            float a=e?memory*acc+r*r:0.f;
            float v=e?clip17(w+rate*r*rsqrtf(1.f+a),-3.f,3.f):0.f;
            if(reset){
                unsigned hash=unsigned(e*131+i*71+int(self.resets)*17)*2654435761u;
                v=clip17(ref+.04f*(float(hash>>24)/127.5f-1.f),-3.f,3.f);
                a=fminf(4.f,.25f*live.e[donor].acc[i]);
                score=-.25f; streak=0.f;
            }
            next.e[e].w[i]=v;
            next.e[e].acc[i]=a;
            if(!i){
                next.e[e].score=score;
                next.e[e].streak=streak;
                next.e[e].resets=self.resets+float(reset);
                merit[e]=score;
            }
        }
        __syncthreads();
        if(t<32){
            // Tie break by stable index, including for the frozen expert.
            float value=t<N?merit[t]:-100.f,best=value;
            #pragma unroll
            for(int q=16;q;q>>=1)best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,q));
            int win=__ffs(__ballot_sync(0xffffffff,value==best))-1;
            if(t<N)next.e[t].wins=live.e[t].wins+float(win==t);
            if(!t){
                next.count=N;next.windows=live.windows+1;
                next.leader=win;next.switches=live.switches+float(win!=donor);
            }
        }
        __syncthreads();
    }
    copyPool(live,rec.prefix[n]);
    __syncthreads();
    if(t<32)mixPool();
    if(!t)start19+=n;
}
