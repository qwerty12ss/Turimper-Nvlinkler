// Independent SM75 hardware timing only. Does not read or change the model.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <algorithm>
#include <random>
#include <vector>
#include <cmath>
using namespace nvcuda;
#define OK(call) do {cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"L%d %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
__global__ void noop(){}
template<int N> __global__ void movebuf(const float *x,float *y){
    int i=threadIdx.x;
    #pragma unroll
    for(int q=0;q<N;q++)y[32*q+i]=x[32*q+i];
}
__global__ void mix4(const float *x,float *y) {
    int i=threadIdx.x;
    y[i]=(x[i]+x[i+32]+x[i+64]+x[i+96])*0.25f;
}
template<int K,int B> __global__ void tiny(const half *a,const half *b,float *c){
    int batch=B==128?blockIdx.x:blockIdx.x/16;
    int start=B==128?threadIdx.x:16*(blockIdx.x&15)+threadIdx.x;
    if(B==32&&threadIdx.x>=16)return;
    for(int j=start;j<256;j+=(B==128?128:256)){
        float v=0;
        #pragma unroll
        for(int p=0;p<K;p++)v=fmaf(__half2float(a[256*batch+16*(j>>4)+p]),__half2float(b[256*batch+16*(j&15)+p]),v);
        c[batch*256+j]=v;
    }
}
__global__ void tiles(const half *a,const half *b,float *c){
    using namespace wmma;
    int k=blockIdx.x*256;
    fragment<matrix_a,16,16,16,half,row_major> A;
    fragment<matrix_b,16,16,16,half,col_major> B;
    fragment<accumulator,16,16,16,float> D;
    load_matrix_sync(A,a+k,16);load_matrix_sync(B,b+k,16);
    fill_fragment(D,0.0f);mma_sync(D,A,B,D);
    store_matrix_sync(c+k,D,16,mem_row_major);
}
const int N=1536,G=128;
int main(int argc,char**argv){
    assert(argc==2);int id=-1,n=-1;OK(cudaGetDeviceCount(&n));assert(n==1);
    OK(cudaDeviceGetByPCIBusId(&id,argv[1]));assert(id==0);OK(cudaSetDevice(0));
    cudaDeviceProp d;OK(cudaGetDeviceProperties(&d,0));
    assert(d.major==7&&d.minor==5&&(d.pciBusID==5||d.pciBusID==130));
    fprintf(stderr,"SM75 bus %d SM %d\n",d.pciBusID,d.multiProcessorCount);
    float *x,*y;half *a,*b;OK(cudaMalloc(&a,2*N));OK(cudaMalloc(&b,2*N));OK(cudaMalloc(&x,4*N));OK(cudaMalloc(&y,4*N));
    half ha[N],hb[N];float hx[N],hy[N];
    std::mt19937 gen(1907);
    for(int i=0;i<N;i++){hx[i]=int(gen()%101)-50;ha[i]=__float2half(float(int(gen()%7)-3));hb[i]=__float2half(float(int(gen()%9)-4));}
    OK(cudaMemcpy(x,hx,4*N,cudaMemcpyHostToDevice));OK(cudaMemcpy(a,ha,2*N,cudaMemcpyHostToDevice));OK(cudaMemcpy(b,hb,2*N,cudaMemcpyHostToDevice));
    cudaStream_t s;OK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cudaEvent_t l,r;OK(cudaEventCreate(&l));OK(cudaEventCreate(&r));
    const char* names[]={"empty","move128","move1024","move4096","mix4","scalar8_b128","scalar16_b128","scalar8_b32","scalar16_b32","wmma16"};
    std::vector<int> order;cudaGraphExec_t ex[10];
    for(int k=0;k<10;k++){
        order.push_back(k);cudaGraph_t graph;
        OK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(int j=0;j<G;j++) switch(k){
            case 0:noop<<<1,32,0,s>>>();break;
            case 1:movebuf<1><<<1,32,0,s>>>(x,y);break;
            case 2:movebuf<8><<<1,32,0,s>>>(x,y);break;
            case 3:movebuf<32><<<1,32,0,s>>>(x,y);break;
            case 4:mix4<<<1,32,0,s>>>(x,y);break;
            case 5:tiny<8,128><<<6,128,0,s>>>(a,b,y);break;
            case 6:tiny<16,128><<<6,128,0,s>>>(a,b,y);break;
            case 7:tiny<8,32><<<96,32,0,s>>>(a,b,y);break;
            case 8:tiny<16,32><<<96,32,0,s>>>(a,b,y);break;
            case 9:tiles<<<6,32,0,s>>>(a,b,y);break;
        }
        OK(cudaStreamEndCapture(s,&graph));OK(cudaGraphInstantiate(ex+k,graph,0ULL));OK(cudaGraphDestroy(graph));
        OK(cudaMemsetAsync(y,255,4*N,s));OK(cudaGraphLaunch(ex[k],s));OK(cudaStreamSynchronize(s));OK(cudaMemcpy(hy,y,4*N,cudaMemcpyDeviceToHost));
        int size[]={0,32,256,1024,32,N,N,N,N,N};
        for(int t=0;t<size[k];t++){
            float v=0;
            if(k<4)v=hx[t];
            else if(k==4)v=(hx[t]+hx[t+32]+hx[t+64]+hx[t+96])*.25f;
            else{int base=t/256*256;for(int u=0;u<((k==5||k==7)?8:16);u++)v+=__half2float(ha[base+16*((t>>4)&15)+u])*__half2float(hb[base+16*(t&15)+u]);}
            assert(hy[t]==v);
        }
    }
    puts("op,rep,us");
    for(int j=-7;j<51;j++){
        std::shuffle(order.begin(),order.end(),gen);
        for(int k:order){float ms;OK(cudaEventRecord(l,s));OK(cudaGraphLaunch(ex[k],s));OK(cudaEventRecord(r,s));OK(cudaEventSynchronize(r));
            OK(cudaEventElapsedTime(&ms,l,r));if(j>=0)printf("%s,%d,%.7f\n",names[k],j,1000*ms/G);}
    }
    fprintf(stderr,"all elements matched\n");
    return 0;
}
