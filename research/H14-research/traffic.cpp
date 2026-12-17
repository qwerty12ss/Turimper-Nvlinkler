// cudaMemcpy-only study. Fictitious payload with the exact layer sizes and offsets.
#include <cuda_runtime.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include <fstream>
#include <vector>
#include <utility>
#include <algorithm>
#include <string>
#define CK(f) do {cudaError_t rc=(f);if(rc!=cudaSuccess){fprintf(stderr,"%s: %s\n",#f,cudaGetErrorString(rc));std::abort();}}while(0)
using B=unsigned char;
constexpr size_t M=1ul<<20;
constexpr int N=6912, L=40, tests=12, R=15;
struct Layer{int at,n;std::vector<std::pair<int,int>> steps;};
float perf[2][R][tests];
int moves[2][4]={};
const char*names[]={"head485","tail101","save_restore101","fill384","stage0","stage7","stage30","stage128","scatter0","scatter7","scatter30","scatter128"};
void worker(int rank){
    CK(cudaSetDevice(rank));
    cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p,rank));
    assert(strstr(p.name,"2080 Ti") && p.major==7 && p.minor==5);
    size_t freeB,total;CK(cudaMemGetInfo(&freeB,&total));assert(freeB>14ul*1024*M);
    Layer plans[4][L];
    std::ifstream in(std::string("copy")+std::to_string(rank)+".txt");
    for(int q=0;q<4;q++){
        int count=0;
        for(auto& l:plans[q]){
            int k;in>>l.at>>l.n>>k;assert(in && l.at>=0 && l.n>0 && l.n<=28 && l.at+l.n<=N && k>=0 && k<=500);
            l.steps.resize(k);count+=l.n;moves[rank][q]+=k;
            for(auto& [dst,src]:l.steps){
                in>>dst>>src; assert(in && src>=-1 && dst>=-1 && src<N && dst<N && dst!=src);
            }
        }
        assert(count==256);
    }
    cudaStream_t s;CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
    B *head,*save,*cpu,*pool[2];
    CK(cudaMallocHost(&cpu,485*M)); memset(cpu,rank+7,485*M);
    CK(cudaMalloc(&head,485*M));CK(cudaMalloc(&save,101*M));
    CK(cudaMemsetAsync(head,0,485*M,s));
    for(int j:{0,1}){
        CK(cudaMalloc(&pool[j],N*(M>>j)));CK(cudaMemsetAsync(pool[j],rank+4,N*(M>>j),s));
    }
    CK(cudaStreamSynchronize(s));
    auto d2d=[&](B*d,const B*x,size_t len){CK(cudaMemcpyAsync(d,x,len,cudaMemcpyDeviceToDevice,s));};
    auto h2d=[&](B*d,const B*x,size_t len){CK(cudaMemcpyAsync(d,x,len,cudaMemcpyHostToDevice,s));};
    for(int round=-2;round<R;round++){
        for(int i=0;i<tests;i++){
            int t=(round+tests+((round&1)?tests-1-i:i))%tests;
            #pragma omp barrier
            CK(cudaEventRecord(a,s));
            if(t==0) h2d(head,cpu,485*M);
            if(t==1) h2d(head+384*M,cpu+384*M,101*M);
            if(t==2){
                d2d(save,head+384*M,101*M);
                d2d(head+384*M,save,101*M);
            }
            if(t==3) h2d(head,cpu,384*M);
            if(t>=4){
                size_t next=0;
                int row=0;
                for(auto& l:plans[t%4]){
                    for(int j:{0,1}){
                        size_t stride=M>>j;
                        B* area=pool[j]+l.at*stride;
                        B* backup=head+(384+28*j)*M;
                        d2d(backup,area,l.n*stride);
                        if(t<8)h2d(area,cpu+next,l.n*stride);
                        else for(int i=0;i<l.n;i++){
                            size_t id=((row+i)*157+53)%256;
                            h2d(area+i*stride,cpu+256*M*j+id*stride,stride);
                        }
                        next+=l.n*stride;
                    }
                    row+=l.n;
                    // Humming would run here. Timing excludes GEMMs and index arithmetic.
                    for(const auto& [dst,src]:l.steps){
                        for(int j:{0,1}){
                            auto addr=[&](int row){return row<0?head+(430+j)*M:pool[j]+row*(M>>j);};
                            d2d(addr(dst),addr(src),M>>j);
                        }
                    }
                    for(int j:{0,1})d2d(pool[j]+l.at*(M>>j),head+(384+28*j)*M,l.n*(M>>j));
                }
                assert(next==384*M);
            }
            CK(cudaEventRecord(b,s));CK(cudaEventSynchronize(b));
            if(round>=0)CK(cudaEventElapsedTime(&perf[rank][round][t],a,b));
        }
    }
    for(auto x:pool)CK(cudaFree(x));
    CK(cudaFree(head));CK(cudaFree(save));CK(cudaFreeHost(cpu));
    CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));CK(cudaStreamDestroy(s));
}
int main(){
    int n;CK(cudaGetDeviceCount(&n));assert(n==2);
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(2)
    {assert(omp_get_num_threads()==2);worker(omp_get_thread_num());}
    printf("test,round,rank0,rank1,slow_ms,rows0,rows1\n");
    for(int t=0;t<tests;t++)for(int r=0;r<R;r++){
        float x=perf[0][r][t],y=perf[1][r][t];
        printf("%s,%d,%.5f,%.5f,%.5f,%d,%d\n",names[t],r,x,y,std::max(x,y),t<4?0:moves[0][t%4],t<4?0:moves[1][t%4]);
    }
}
