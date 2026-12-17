#include "src/candidate.cu"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
using namespace sm75tree;
void check(int err){if(err){fprintf(stderr,"CUDA: %s\n",cudaGetErrorString((cudaError_t)err));exit(2);}}
__global__ void setupRows(int *t,int *path,int *count,int n,int y){
    int i=threadIdx.x;
    if(i<8){path[i]=i;t[i]=y;}
    if(!i){a17.steps=1;start19=0;*count=n;}
    for(int u=0;u<7;u++){
        if(!i)outside[u]=1;
        a17.token[u][i]=i;
        for(int j=0;j<16;j++)a17.X[u][j][i]=float(i==j);
        beforeMix[u][i]=0.f;
    }
}
int main(int argc,char **argv){
    assert(argc==2);
    cudaDeviceProp p;check(cudaGetDeviceProperties(&p,0));assert(p.major==7&&p.minor==5);
    int *t;check(cudaMalloc(&t,17*4));int *path=t+8,*cnt=t+16;
    Pool seed{},x; Record r[4];
    cudaEvent_t b,e;check(cudaEventCreate(&b));check(cudaEventCreate(&e));
    for(int N:{2,4,8,16,32}){
        seed=Pool{};seed.count=N;
        seed.e[1].w[3]=1;seed.e[1].w[6]=-1;
        check(configPool(N,&seed,0));
        setupRows<<<1,16>>>(t,path,cnt,8,3);
        compete<<<1,512>>>(t,path,cnt);
        check(snapshotPool(r));
        auto &a=r[0].prefix;
        assert(r[0].n==8&&r[0].start==0&&!memcmp(&a[0],&seed,sizeof(seed)));
        assert(!memcmp(&a[7],&a[8],sizeof(Pool)));
        for(int pos=1;pos<=7;pos++){
            assert(a[pos].leader==1 && a[pos].switches==1);
            assert(!memcmp(a[pos].e,seed.e,35*sizeof(float)));
            double den=15+exp(1.)+exp(-1.);
            assert(fabs(a[pos].e[1].score-fmin(2.,pos*(1.+log(17/den))))<1e-5);
            for(int j=0;j<16;j++){
                double v=seed.e[1].w[j],g=pos*((j==3)-exp(v)/den)-.002*v;
                assert(fabs(a[pos].e[1].w[j]-(v+.2*g/sqrt(1+g*g)))<2e-6);
            }
        }
        // No update through an unattached leaf, and no effect of a longer suffix.
        x=a[3];
        check(configPool(N,&seed,0));
        setupRows<<<1,16>>>(t,path,cnt,3,3);
        compete<<<1,512>>>(t,path,cnt);
        check(snapshotPool(r));
        assert(!memcmp(&x,&r[0].prefix[3],sizeof(x)));
        // A subsequent, opposite outcome switches the winner back to the anchor.
        setupRows<<<1,16>>>(t,path,cnt,7,6);
        compete<<<1,512>>>(t,path,cnt);check(snapshotPool(r));
        assert(r[0].prefix[7].leader!=1);
        // Force a chronic loser just across the replacement threshold.
        seed.e[1].score=-3;seed.e[1].streak=95;
        check(configPool(N,&seed,0));
        setupRows<<<1,16>>>(t,path,cnt,1,16); // outside
        compete<<<1,512>>>(t,path,cnt);check(snapshotPool(r));
        assert(r[0].prefix[1].e[1].resets==1 && r[0].prefix[1].e[1].streak==0);
        for(float f:r[0].prefix[1].e[1].w)assert(fabsf(f)<=.041f);
        assert(!memcmp(r[0].prefix[1].e,seed.e,35*sizeof(float)));
        for(int n:{1,3,5,7}){
            check(configPool(N,&seed,0));
            setupRows<<<1,16>>>(t,path,cnt,n,1);
            cudaStream_t stream;check(cudaStreamCreate(&stream));
            cudaGraph_t graph;cudaGraphExec_t exec;
            check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for(int k=0;k<64;k++)compete<<<1,512,0,stream>>>(t,path,cnt);
            check(cudaStreamEndCapture(stream,&graph));
            check(cudaGraphInstantiate(&exec,graph,0ULL));
            check(cudaGraphLaunch(exec,stream));check(cudaStreamSynchronize(stream));
            check(cudaEventRecord(b,stream));
            for(int j=0;j<30;j++)check(cudaGraphLaunch(exec,stream));
            check(cudaEventRecord(e,stream));check(cudaEventSynchronize(e));
            float ms;check(cudaEventElapsedTime(&ms,b,e));
            printf("%d,%d,%.4f\n",N,n,1000*ms/(30*64));
            check(cudaGraphExecDestroy(exec));check(cudaGraphDestroy(graph));check(cudaStreamDestroy(stream));
        }
    }
    fprintf(stderr,"GPU checks passed for all N\n");
    return 0;
}
