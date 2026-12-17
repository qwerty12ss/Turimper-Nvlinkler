// H10/5 SM75, 8 rows, row-major W[N,2048], X[8,2048]. No cross-warp reductions.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <cstring>

using U=unsigned;
struct F {
 float acc[4]={};
 __device__ __forceinline__ void step(U a,U b,U x){
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};":
   "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3]):"r"(a),"r"(b),"r"(x));
 }
 __device__ __forceinline__ void store(half *out,int n,int block,int lane){
  #pragma unroll
  for(int j=0;j<4;j++)out[(2*(lane&3)+(j&1))*n+block*16+(lane>>2)+8*(j/2)]=__float2half_rn(acc[j]);
 }
};

// Each lane owns two weights and two token activations per matrix fragment.
// Direct loads use 16 B per 4-lane group. No permutations, no weight repacking.
template<int DEPTH> __global__ void direct5(const U *__restrict__ x,const U *__restrict__ w,half *out,int n) {
 const int lane=threadIdx.x,block=blockIdx.x;
 const int row=lane>>2,pair=lane&3;
 const U *a=w+(block*16+row)*1024+pair;
 const U *b=a+8*1024;
 const U *v=x+row*1024+pair;
 F f;
 #pragma unroll DEPTH
 for(int k=0;k<1024;k+=4) f.step(a[k],b[k],v[k]);
 f.store(out,n,block,lane);
}

// 32 FP16 per row, 80-byte pitch to rotate rows between the bank groups.
// For one warp, each lane loads 8 weights from two separate rows + 8 activations.
// For three warps, two loader warps and a consumer share two buffers.
struct Tile { uint4 v[24][5]; };
__device__ __forceinline__ void consume(const Tile &buf, F &f,int lane){
 #pragma unroll
 for(int s=0;s<4;s++){
   unsigned aw=__cvta_generic_to_shared(&buf.v[lane&15][s]);
   unsigned ax=__cvta_generic_to_shared(&buf.v[16+(lane&7)][s]);
   U q,r,x;
   asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];":"=r"(q),"=r"(r):"r"(aw):"memory");
   asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];":"=r"(x):"r"(ax):"memory");
   f.step(q,r,x);
 }
}

template<bool EXTRA> __global__ void staged5(const uint4 *__restrict__ x,const uint4 *__restrict__ w,half *out,int n){
 __shared__ Tile buf[2];
 int lane=threadIdx.x&31,warp=threadIdx.x>>5;
 int block=blockIdx.x,row=lane>>2,q=lane&3;
 const uint4 *a=w+(block*16+row)*256+q;
 const uint4 *v=x+row*256+q;
 F f;
 if constexpr(!EXTRA){
   #pragma unroll 2
   for(int i=0;i<64;i++){
     Tile &b=buf[i&1];
     uint4 d0=a[4*i],d1=a[4*i+8*256],act=v[4*i];
     b.v[row][q]=d0;b.v[8+row][q]=d1;b.v[16+row][q]=act;
     __syncwarp();
     consume(b,f,lane);
     __syncwarp();
   }
 }else{
   // Loaders fill alternate tiles. Every warp reaches all 65 barriers.
   #pragma unroll 2
   for(int i=0;i<=64;i++){
     if(warp==0){
       if(i)consume(buf[(i-1)&1],f,lane);
     }else if(i<64){
       Tile &b=buf[i&1];
       if(warp==1){b.v[row][q]=a[i*4];b.v[16+row][q]=v[i*4];}
       else b.v[8+row][q]=a[i*4+8*256];
     }
     __syncthreads();
   }
 }
 if(!warp)f.store(out,n,block,lane);
}

struct Plan {
 cublasLtHandle_t handle=nullptr;
 cublasLtMatrixLayout_t w=nullptr, x=nullptr, y=nullptr;
 cublasLtMatmulDesc_t op=nullptr;
 int n;
 Plan(int n):n(n){}
 ~Plan(){
    if(op)cublasLtMatmulDescDestroy(op);
    if(w)cublasLtMatrixLayoutDestroy(w);
    if(x)cublasLtMatrixLayoutDestroy(x);
    if(y)cublasLtMatrixLayoutDestroy(y);
    if(handle)cublasLtDestroy(handle);
 }
};

extern "C" size_t version5(){return cublasLtGetVersion();}
extern "C" void close5(Plan *p){delete p;}
extern "C" Plan *create5(int n){
 if(n!=2048 && n!=6144)return nullptr;
 Plan *p=new Plan(n);
 cublasOperation_t trans=CUBLAS_OP_T;
 // C_col[N,8] = transpose(W_col[2048,N]) * X_col[2048,8].
 if(cublasLtCreate(&p->handle) ||
    cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F) ||
    cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)) ||
    cublasLtMatrixLayoutCreate(&p->w,CUDA_R_16F,2048,n,2048) ||
    cublasLtMatrixLayoutCreate(&p->x,CUDA_R_16F,2048,8,2048) ||
    cublasLtMatrixLayoutCreate(&p->y,CUDA_R_16F,n,8,n)){
   delete p;return nullptr;
 }
 return p;
}
struct Record {
 cublasLtMatmulAlgo_t algo;
 uint64_t bytes;
 int id, split;
};
static_assert(sizeof(Record)==80,"cuBLASLt ABI");
extern "C" int list5(Plan *p,size_t ws,Record *out){
 cublasLtMatmulPreference_t pref;
 if(cublasLtMatmulPreferenceCreate(&pref))return -1;
 cublasLtMatmulHeuristicResult_t res[32]={};
 int count=0;
 uint32_t align=16;
 int status=cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws));
 for(int i=0;i<4;i++)status|=cublasLtMatmulPreferenceSetAttribute(pref,
  (cublasLtMatmulPreferenceAttributes_t)(CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES+i),&align,sizeof(align));
 if(!status)status=cublasLtMatmulAlgoGetHeuristic(p->handle,p->op,p->w,p->x,p->y,p->y,pref,32,res,&count);
 cublasLtMatmulPreferenceDestroy(pref);
 // Some versions expose no additional algorithm for a requested workspace.
 if(status==CUBLAS_STATUS_NOT_SUPPORTED)return 0;
 if(status)return -100-status;
 int valid=0;
 for(int i=0;i<count;i++){
    auto &r=res[i];
    if(r.state!=CUBLAS_STATUS_SUCCESS || r.workspaceSize>ws)continue;
    int id=-1,split=-1;
    size_t sz;
    if(cublasLtMatmulAlgoConfigGetAttribute(&r.algo,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),&sz) ||
       cublasLtMatmulAlgoConfigGetAttribute(&r.algo,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,&split,sizeof(split),&sz))continue;
    if(split>1)continue;
    cublasLtMatmulHeuristicResult_t verified={};
    if(cublasLtMatmulAlgoCheck(p->handle,p->op,p->w,p->x,p->y,p->y,&r.algo,&verified) ||
       verified.state!=CUBLAS_STATUS_SUCCESS || verified.workspaceSize>ws)continue;
    out[valid++]={r.algo,verified.workspaceSize,id,split};
 }
 return valid;
}
extern "C" int run5(int n,int mode,Plan *p,const Record *rec,void *ws,const U*x,const U*w,half*out,cudaStream_t st){
 if(n!=2048 && n!=6144)return -1;
 switch(mode){
  case 1:direct5<8><<<n/16,32,0,st>>>(x,w,out,n);break;
  case 2:direct5<16><<<n/16,32,0,st>>>(x,w,out,n);break;
  case 3:staged5<false><<<n/16,32,0,st>>>((const uint4*)x,(const uint4*)w,out,n);break;
  case 4:staged5<true><<<n/16,96,0,st>>>((const uint4*)x,(const uint4*)w,out,n);break;
  case 0:{
   if(!p||!rec||p->n!=n)return -2;
   float one=1,zero=0;
   return (int)cublasLtMatmul(p->handle,p->op,&one,w,p->w,x,p->x,&zero,out,p->y,out,p->y,&rec->algo,ws,rec->bytes,st);
  }
  default:return -3;
 }
 return (int)cudaPeekAtLastError();
}
