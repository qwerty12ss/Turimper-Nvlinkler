#include <cuda_runtime.h>
#include <stdint.h>
struct Record { unsigned long long time,tag; };
__device__ Record stamps[2097152];
__device__ int nrec=-1;
__device__ __forceinline__ void stamp(int i){
    unsigned long long now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    int n=nrec;
    if(n>=0 && n<2097152){stamps[n]={now,(unsigned long long)i}; nrec=n+1;}
}
extern "C" int record_begin(){
    int n=0;return cudaMemcpyToSymbol(nrec,&n,sizeof(n));
}
extern "C" int record_end(Record* events){
    int n=-1,stop=-1;
    if(cudaMemcpyFromSymbol(&n,nrec,sizeof(n))||n<0||n>=2097152)return -1;
    if(cudaMemcpyToSymbol(nrec,&stop,sizeof(stop)))return -2;
    if(cudaMemcpyFromSymbol(events,stamps,n*sizeof(Record)))return -3;
    return n;
}
__global__ void tag_hc1(){stamp(0);}
__global__ void tag_ple(){stamp(1);}
__global__ void tag_hc2(){stamp(2);}
__global__ void tag_gdn(){stamp(3);}
__global__ void tag_qsa(){stamp(4);}
__global__ void tag_hc3(){stamp(5);}
__global__ void tag_moe(){stamp(6);}
__global__ void tag_tail(){stamp(7);}
__global__ void tag_verify(){stamp(8);}
__global__ void tag_draft(){stamp(9);}
__global__ void tag_commit(){stamp(10);}
__global__ void tag_AR_end0(){stamp(11);}
__global__ void tag_AR_exit(){stamp(12);}
__global__ void tag_cacheStart(){stamp(13);}
__global__ void tag_cacheEnd(){stamp(14);}
__global__ void tag_tick(){stamp(15);}
__global__ void tag_launch(){stamp(16);}
__global__ void tag_ready(){stamp(17);}
__global__ void tag_candidate(){stamp(18);}
extern "C" void mark(int i,cudaStream_t s){switch(i){case 0:tag_hc1<<<1,1,0,s>>>();break;case 1:tag_ple<<<1,1,0,s>>>();break;case 2:tag_hc2<<<1,1,0,s>>>();break;case 3:tag_gdn<<<1,1,0,s>>>();break;case 4:tag_qsa<<<1,1,0,s>>>();break;case 5:tag_hc3<<<1,1,0,s>>>();break;case 6:tag_moe<<<1,1,0,s>>>();break;case 7:tag_tail<<<1,1,0,s>>>();break;case 8:tag_verify<<<1,1,0,s>>>();break;case 9:tag_draft<<<1,1,0,s>>>();break;case 10:tag_commit<<<1,1,0,s>>>();break;case 11:tag_AR_end0<<<1,1,0,s>>>();break;case 12:tag_AR_exit<<<1,1,0,s>>>();break;case 13:tag_cacheStart<<<1,1,0,s>>>();break;case 14:tag_cacheEnd<<<1,1,0,s>>>();break;case 15:tag_tick<<<1,1,0,s>>>();break;case 16:tag_launch<<<1,1,0,s>>>();break;case 17:tag_ready<<<1,1,0,s>>>();break;case 18:tag_candidate<<<1,1,0,s>>>();break;}}
