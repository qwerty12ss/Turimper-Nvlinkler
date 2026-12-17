#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert>
#include <cuda_fp16.h>
#include <cstdio>
#include <dlfcn.h>
using U=unsigned;
using H=__half;
#define E(x) assert((x)==0)
int main(int argc,char** argv){
 assert(argc>=3);
 int dev;E(cudaDeviceGetByPCIBusId(&dev,argv[1]));E(cudaSetDevice(dev));
 auto h=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);assert(h);
 using f=int(*)(int,const U*,U*,const U*,H*,int,cudaStream_t);
 auto run=(f)dlsym(h,"run18");assert(run);
 using c=int(*)(int,const U*,U*,int,int,U*,cudaStream_t);
 auto pack=(c)dlsym(h,"p13codec");assert(pack);
 cublasHandle_t handle;E(cublasCreate(&handle));
 U *x,*tmp,*w,*z,*bad;
 H* y;
 int maxn=124160;
 E(cudaMalloc(&x,32768)); E(cudaMalloc(&tmp,32768)); E(cudaMalloc(&y,maxn*16));
 E(cudaMalloc(&w,maxn*4096));E(cudaMalloc(&z,maxn*3328));E(cudaMalloc(&bad,4));
 E(cudaMemset(x,0x33,32768));E(cudaMemset(w,0x28,maxn*4096));E(cudaMemset(bad,0,4));
 E(pack(0,w,z,maxn,2048,bad,nullptr));
 float a=1,b=0;
 auto stat=dlopen(argv[3],RTLD_NOW|RTLD_LOCAL);assert(stat);
 auto head=dlopen(argv[4],RTLD_NOW|RTLD_LOCAL);assert(head);
 using f12=int(*)(int,const U*,const U*,const U*,const U*,H*,int,int,int,int,cudaStream_t);
 using hf=int(*)(int,const U*,U*,const U*,const U*,H*,cudaStream_t);
 auto gemm=(f12)dlsym(stat,"gemm15");assert(gemm);
 auto hh=(hf)dlsym(head,"h18");assert(hh);
 U *wp;E(cudaMalloc(&wp,maxn*3072));E(cudaMemset(wp,0x28,maxn*3072));
 U *meta;E(cudaMalloc(&meta,maxn*32));E(cudaMemset(meta,0,maxn*32));
 int ns[]={2048,6144,124160};
 for(int n:ns){
    E(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,8,2048,&a,w,CUDA_R_16F,2048,x,CUDA_R_16F,2048,&b,y,CUDA_R_16F,n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    E(run(10,x,tmp,z,y,n,nullptr));
    E(gemm(9,x,wp,meta,bad,y,n,2048,0,0,nullptr));
    E(gemm(9,x,wp,meta,bad,y,n,2048,1,0,nullptr));
    if(n==maxn)E(hh(13,x,tmp,wp,meta,y,nullptr));
 }
 auto fu=dlopen(argv[5],RTLD_NOW|RTLD_LOCAL);assert(fu);
 auto old=dlopen(argv[6],RTLD_NOW|RTLD_LOCAL);assert(old);
 using fold=int(*)(const U*,const U*,U*,int,int,int,cudaStream_t);
 using fnew=int(*)(int,const U*,const U*,U*,U*,H*,H*,int,cudaStream_t);
 auto dn=(fold)dlsym(old,"rundn");auto join=(fnew)dlsym(fu,"fuse18");assert(dn&&join);
 U *p;E(cudaMalloc(&p,65536));
 E(dn(w,z,p,272,28,8,nullptr));E(join(0,w,z,p,meta,y,y+2048,272,nullptr));
 E(cudaDeviceSynchronize());E(cublasDestroy(handle));
}
