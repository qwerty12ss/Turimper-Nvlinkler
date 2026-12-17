#include <cuda_runtime.h>
#include <mma.h>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <cstdlib>
#include <vector>
using namespace nvcuda;
#define CK(x) do{auto rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"cuda %d %s\n",__LINE__,cudaGetErrorString(rc));exit(4);}}while(0)
__global__ void sweep(const uint4* __restrict__ in,unsigned* out){
    constexpr int stride=4096*128;
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    unsigned sum=0;
    #pragma unroll
    for(int k=0;k<4;k++){
        uint4 w=in[i+k*stride];sum+=w.x+w.y+w.z+w.w;
    }
    out[i]=sum;
}
__global__ void compute(float* out){
    __shared__ __align__(32) half s[256];
    s[threadIdx.x]=__float2half_rn(1.f);__syncthreads();
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
    wmma::fragment<wmma::accumulator,16,16,16,float> c[4];
    wmma::load_matrix_sync(a,s,16);wmma::load_matrix_sync(b,s,16);
    #pragma unroll
    for(int j=0;j<4;j++)wmma::fill_fragment(c[j],0.f);
    #pragma unroll 4
    for(int k=0;k<64;k++){
        #pragma unroll
        for(int j=0;j<4;j++)wmma::mma_sync(c[j],a,b,c[j]);
    }
    // Keep distinct dependencies with four externally observable outputs.
    int tid=blockDim.x*blockIdx.x+threadIdx.x;
    #pragma unroll
    for(int j=0;j<4;j++){float v=0;
        #pragma unroll
        for(int t=0;t<c[j].num_elements;t++) v+=c[j].x[t];
        out[j*512*256+tid]=v;
    }
}
static cudaStream_t stream;
static uint4* input;
static unsigned *output;
static cudaGraphExec_t execs[2];
static void one(int mode){
    if(mode==0)sweep<<<4096,128,0,stream>>>(input,output);
    else compute<<<512,256,0,stream>>>((float*)output);
}
extern "C" void wait_load(){CK(cudaStreamSynchronize(stream));}
extern "C" void launch_load(int mode){CK(cudaGraphLaunch(execs[mode],stream));}
extern "C" void check_load(int mode){
    std::vector<unsigned> h(4096*128);CK(cudaMemcpy(h.data(),output,h.size()*4,cudaMemcpyDeviceToHost));
    float val=8192.f;unsigned bits;memcpy(&bits,&val,4);
    for(auto x:h)assert(x==(mode?bits:0x10101010u));
}
extern "C" void init_load(){
    int n;CK(cudaGetDeviceCount(&n));assert(n==1);
    cudaDeviceProp p{};CK(cudaGetDeviceProperties(&p,0));
    const unsigned char expected[]={0xe8,0xf7,0x5e,0xf9,0xa7,0xa5,0x85,0x7b,0x57,0xc9,0xb3,0x03,0xa0,0x4f,0x62,0x41};
    assert(!memcmp(expected,p.uuid.bytes,16)&&p.pciBusID==5&&p.major==7&&p.minor==5);
    CK(cudaSetDevice(0));CK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CK(cudaMalloc(&input,32<<20));CK(cudaMalloc(&output,2<<20));CK(cudaMemsetAsync(input,1,32<<20,stream));
    for(int i=0;i<2;i++){
        cudaFuncAttributes a{};
        if(i) {CK(cudaFuncGetAttributes(&a,compute));}
        else {CK(cudaFuncGetAttributes(&a,sweep));}
        int blocks=0;
        if(i) {CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,compute,256,0));}
        else {CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,sweep,128,0));}
        fprintf(stderr,"CUDA %s SM=%d regs=%d shared=%zu maxCTA=%d\n",i?"hmma":"sweep",p.multiProcessorCount,a.numRegs,a.sharedSizeBytes,blocks);
        one(i);wait_load();check_load(i);
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for(int k=0;k<(i?48:112);k++)one(i);
        CK(cudaStreamEndCapture(stream,&graph));CK(cudaGraphInstantiate(&execs[i],graph,0));CK(cudaGraphDestroy(graph));
        launch_load(i);wait_load();check_load(i);
    }
}
extern "C" void end_load(){
    for(auto e:execs) {CK(cudaGraphExecDestroy(e));}
    CK(cudaFree(input));CK(cudaFree(output));CK(cudaStreamDestroy(stream));
}
