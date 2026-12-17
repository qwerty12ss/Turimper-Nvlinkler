#include <initializer_list>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>
namespace {
cublasLtHandle_t handle=nullptr;
cublasLtMatrixLayout_t A=nullptr,B=nullptr,C=nullptr;
cublasLtMatmulDesc_t desc=nullptr;
cublasLtMatmulHeuristicResult_t ids[32];
#define CK(f) do{int r=(int)(f);if(r)return -r;}while(0)
}
extern "C" int prepare(int m,int n,int k,size_t bytes) {
 if(!handle){CK(cublasLtCreate(&handle));}
 if(A){CK(cublasLtMatrixLayoutDestroy(A));CK(cublasLtMatrixLayoutDestroy(B));CK(cublasLtMatrixLayoutDestroy(C));CK(cublasLtMatmulDescDestroy(desc));}
 CK(cublasLtMatrixLayoutCreate(&A,CUDA_R_16F,k,n,k));
 CK(cublasLtMatrixLayoutCreate(&B,CUDA_R_16F,k,m,k));
 CK(cublasLtMatrixLayoutCreate(&C,CUDA_R_16F,n,m,n));
 CK(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
 cublasOperation_t tr=CUBLAS_OP_T;
 CK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&tr,sizeof(tr)));
 cublasLtMatmulPreference_t pref;
 CK(cublasLtMatmulPreferenceCreate(&pref));
 CK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
 int num=0;
 CK(cublasLtMatmulAlgoGetHeuristic(handle,desc,A,B,C,C,pref,32,ids,&num));
 CK(cublasLtMatmulPreferenceDestroy(pref));return num;
}
extern "C" int desc20(int idx,int *p){
 size_t len;
 for(auto field:{CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_STAGES_ID}){
   CK(cublasLtMatmulAlgoConfigGetAttribute(&ids[idx].algo,field,p++,4,&len));
 }
 return 0;
}
extern "C" int gemm20(int idx,const void*x,const void*w,void*y,void*tmp,size_t cap,cudaStream_t st) {
 float one=1.0f,zero=0.0f;
 CK(cublasLtMatmul(handle,desc,&one,w,A,x,B,&zero,y,C,y,C,&ids[idx].algo,tmp,cap,st));
 return 0;
}
extern "C" size_t required20(int idx){return ids[idx].workspaceSize;}
