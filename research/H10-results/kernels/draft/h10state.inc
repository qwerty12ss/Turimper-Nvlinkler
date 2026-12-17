// H10 laboratory only. Copy settings outside the graph once per request.
// 7 depths * 2 incoming branch classes * 4 confidence buckets, then
// (inverse-temperature increment, edge residual coefficient) for both classes.
constexpr int CELLS=56, FIT=60, LIMIT=16384, COLS=36, STATS=64, AUX=32;
struct Settings {
    int mode, diag;
    float table[FIT];
};
__device__ Settings ctl;
__device__ int counters[STATS];
__device__ float observations[LIMIT][COLS];
struct Frame {
    int raw[7][16], proposed[7][16], bucket[7];
    float logits[7][16], residual[7][16];
};
__device__ Frame frame;
struct Feedback {
    int latest[AUX],seen,cursor;
    unsigned char speculative[124160];
};
__device__ Feedback fb;
extern "C" int config10(int mode,int diag,const float *settings){
    if(mode<0 || mode>3 || !settings)return cudaErrorInvalidValue;
    Settings config{mode,diag,{}};
    for(int k=0;k<FIT;k++)config.table[k]=settings[k];
    cudaError_t e=cudaMemcpyToSymbol(ctl,&config,sizeof(config));
    if(e!=cudaSuccess)return e;
    void *p=nullptr;
    e=cudaGetSymbolAddress(&p,counters); if(e!=cudaSuccess)return e;
    e=cudaMemset(p,0,sizeof(counters)); if(e!=cudaSuccess)return e;
    e=cudaGetSymbolAddress(&p,fb); if(e!=cudaSuccess)return e;
    return cudaMemset(p,0,sizeof(fb));
}
extern "C" int fetch10(int *counts,float *rows){
    auto e=cudaMemcpyFromSymbol(counts,counters,sizeof(counters));
    if(e!=cudaSuccess || !rows || !counts[2])return e;
    int n=counts[2]>LIMIT ? LIMIT : counts[2];
    return cudaMemcpyFromSymbol(rows,observations,n*COLS*sizeof(float));
}
// Collect only visited parents. Store feature rows, never raw IDs or prompt text on host.
// The last built node (7) has no expanded frontier. Its raw candidate set still exists.
__device__ void record10(const Node *tree,const int *target,const int *path,int n){
    int i=threadIdx.x;
    if(i==0){
        counters[0]++;
        counters[1]+=n-1;
        counters[3]+=(n==8);
        counters[16+n-1]++;
    }
    if(i<16){
        for(int d=0;d<n && d<7;d++){
            int u=path[d], t=target[u];
            unsigned raw=__ballot_sync(0xffff,frame.raw[d][i]==t);
            unsigned matches=__ballot_sync(0xffff,u<7 && frame.proposed[u][i]==t);
            if(!i && d==n-1){
                counters[4]+=raw!=0;
                counters[5]+=raw==0;
                counters[6]+=u==7;
                counters[7]+=u<7 && matches!=0;
                counters[8]+=u<7 && !matches && raw;
                counters[9]+=tree[u].children==4;
                counters[24+d]+=(raw!=0);
                counters[32+d]+=(raw==0);
                counters[43]+=tree[u].children==0;
            }
            if(u==7)break;
            int k=0;
            if(!i){
                k=counters[2]++;
                counters[10]+=matches!=0;
                counters[11]+=matches && !raw;
                counters[12]+=(d<n-1 && !matches);
            }
            k=__shfl_sync(0xffff,k,0,16);
            if(k>=LIMIT)continue;
            float *row=observations[k];
            if(!i){
                row[0]=frame.bucket[u];
                row[1]=__ffs(matches)-1;
                row[2]=tree[u].children;
                row[3]=(d<n-1);
            }
            row[4+i]=frame.logits[u][i];
            row[20+i]=frame.residual[u][i];
        }
    }
}
