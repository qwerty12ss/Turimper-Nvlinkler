#include "src/h22.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <algorithm>
#define CALL(a) do {cudaError_t e1=(cudaError_t)(a);if(e1!=cudaSuccess){fprintf(stderr,"L%d %s\n",__LINE__,cudaGetErrorString(e1));exit(2);}}while(0)
template<class T>T* alloc(size_t n=1){
    T* p; CALL(cudaMalloc(&p,n*sizeof(T)));CALL(cudaMemset(p,0,n*sizeof(T)));return p;
}
int main(int argc,char** argv){
    int dev=-1;
    CALL(cudaDeviceGetByPCIBusId(&dev,"0000:05:00.0"));
    CALL(cudaSetDevice(dev));
    cudaDeviceProp info;
    CALL(cudaGetDeviceProperties(&info,dev));
    if(info.pciBusID!=5||info.major!=7||info.minor!=5||!strstr(info.name,"2080 Ti"))return 3;
    auto p=alloc<Params>();auto e=alloc<Example>();auto out=alloc<Example>(32);
    half *y=alloc<half>(16384),*z=alloc<half>(16384),*co=alloc<half>(4096),*t=alloc<half>(16384);
    float *acc=alloc<float>(64),*u=alloc<float>(112),*scale=alloc<float>(8);
    auto h=alloc<short>(16384);auto ids=alloc<int>(112);auto path=alloc<int>(8);
    half* gu=alloc<half>(49152);
    half* gain=alloc<half>(12288);
    int val=511;
    CALL(cudaMemcpy(p,&val,4,cudaMemcpyHostToDevice));
    CALL(cudaMemset(y,36,32768));CALL(cudaMemset(p->A,18,32768));CALL(cudaMemset(p->B,13,32768));
    std::array<float,8> k{1,2,4,8,2,4,8,16};
    CALL(cudaMemcpy(scale,k.data(),32,cudaMemcpyHostToDevice));
    cudaStream_t s;CALL(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    auto iter=[&](int i,int parts){
        if(parts&32)CALL(att22(p,e,y,h,s));
        if(parts&64)CALL(pre22(e,p,y,co,s));
        if(parts&128)CALL(gate22(p,gain,gu,0,s));
        if(parts&1)CALL(down22(y,co,512,z,p,acc,e,scale,s));
        if(parts&2)CALL(norm22(e,p,h,z,1,s));
        if(parts&4)CALL(top22(e,p,ids,u,path,4,s));
        if(parts&8)CALL(store_window22(e,ids,path,path,t,out+i,sizeof(Example),s));
    };
    CALL(cudaDeviceSynchronize());
    if(argc>1){
        iter(0,239);CALL(cudaStreamSynchronize(s));return 0;
    }
    void* host;CALL(cudaMallocHost(&host,32*sizeof(Example)));
    printf("mask,bits,median_us,p95_us\n");
    for(int bits:{0,511}){
        CALL(cudaMemcpy(p,&bits,4,cudaMemcpyHostToDevice));
        for(int parts:{32,64,128,231,239,255}){
            cudaGraph_t graph;cudaGraphExec_t exec;
            CALL(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
            for(int i=0;i<32;i++)iter(i,parts);
            if(parts&16)CALL(cudaMemcpyAsync(host,out,32*sizeof(Example),cudaMemcpyDeviceToHost,s));
            CALL(cudaStreamEndCapture(s,&graph));
            CALL(cudaGraphInstantiate(&exec,graph,0));
            for(int i=0;i<12;i++)CALL(cudaGraphLaunch(exec,s));
            cudaEvent_t ev[42];
            for(auto& x:ev)CALL(cudaEventCreate(&x));
            for(int j=0;j<42;j++){
                if(j)for(int q=0;q<4;q++)CALL(cudaGraphLaunch(exec,s));
                CALL(cudaEventRecord(ev[j],s));
            }
            CALL(cudaStreamSynchronize(s));
            float ms[41];
            for(int j=0;j<41;j++)CALL(cudaEventElapsedTime(&ms[j],ev[j],ev[j+1]));
            std::sort(ms,ms+41);
            printf("%d,%d,%.4f,%.4f\n",parts,bits,ms[20]*1000/128,ms[38]*1000/128);
            for(auto x:ev)CALL(cudaEventDestroy(x));
            CALL(cudaGraphExecDestroy(exec));CALL(cudaGraphDestroy(graph));
        }
    }
    CALL(cudaFreeHost(host));return 0;
}
