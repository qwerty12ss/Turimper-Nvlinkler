// K7, TP2, SM75. One warp owns 1 or 2 rows of the 128x128 FP32 state.
// No block or grid synchronization within the recurrent pass.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct State {int64_t src,dst,offsets,cols,stride,bytes,mode;};
constexpr int W=260, H=16, T=8;
__device__ __forceinline__ float4 mul(float4 a,float s){
    return make_float4(__fmul_rn(a.x,s),__fmul_rn(a.y,s),__fmul_rn(a.z,s),__fmul_rn(a.w,s));
}
__device__ __forceinline__ float4 update(float4 h,float4 k,float d){
    return make_float4(__fmaf_rn(k.x,d,h.x),__fmaf_rn(k.y,d,h.y),
                       __fmaf_rn(k.z,d,h.z),__fmaf_rn(k.w,d,h.w));
}
// Keep the two pair reductions and five butterfly steps from the
// sm_75 Triton reference. Even one changed FMA perturbs the next row.
__device__ __forceinline__ float dot(float4 a,float4 b){
    float x=__fmaf_rn(a.x,b.x,__fmul_rn(a.y,b.y));
    float z=__fmaf_rn(a.z,b.z,__fmul_rn(a.w,b.w));
    float f=__fadd_rn(x,z);
    #pragma unroll
    for(int s=16;s;s>>=1) f=__fadd_rn(f,__shfl_xor_sync(0xffffffff,f,s));
    return f;
}
template<int R,bool VEC>
__global__ void verifyRows(const float* __restrict__ bank, const int* __restrict__ tree,
                          float* __restrict__ terms, half* __restrict__ out){
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int row=(tid>>5)*R, head=row>>7, v=row&127, lane=tid&31;
    const int64_t src=((const int64_t*)(terms+T*H*W))[8];
    if(src<=0)return;
    const float4 *b=(const float4*)(bank+src)+row*32+lane;
    float4 h[R], saved[6][R];
    float vt[T][R];
    #pragma unroll
    for(int i=0;i<T;i++){
        const float* p=terms+(i*H+head)*W+128+v;
        if constexpr(VEC){
            float2 f=*reinterpret_cast<const float2*>(p);
            vt[i][0]=f.x;vt[i][1]=f.y;
        }else{
            #pragma unroll
            for(int r=0;r<R;r++)vt[i][r]=p[r];
        }
    }
    __syncwarp();
    #pragma unroll
    for(int r=0;r<R;r++) h[r]=b[r*32];
    #pragma unroll
    for(int i=0;i<T;i++){
        float* entry=terms+(i*H+head)*W;
        const float* sharedK=entry-(head&1)*W;
        const float4 key=((const float4*)sharedK)[lane];
        const float4 q=((const float4*)(sharedK+W))[lane];
        const float decay=entry[256], beta=entry[257];
        const int parent=tree[16*i+8];
        // Last child of node 6 is necessarily consecutive. Accesses to
        // saved[] use compile-time indices to keep snapshots in registers.
        #pragma unroll
        for(int p=0;p<i-1;p++){
            if(parent==p){
                #pragma unroll
                for(int r=0;r<R;r++) h[r]=saved[p][r];
            }
        }
        float d[R],o[R];
        #pragma unroll
        for(int r=0;r<R;r++){
            const float value=vt[i][r];
            h[r]=mul(h[r],decay);
            d[r]=__fmul_rn(__fsub_rn(value,dot(h[r],key)),beta);
            h[r]=update(h[r],key,d[r]);
            o[r]=dot(h[r],q);
            if(i<6) saved[i][r]=h[r];
        }
        // Every input V belongs to just one warp. Its slot becomes delta.
        if(lane==0){
            #pragma unroll
            for(int r=0;r<R;r++){
                entry[128+v+r]=d[r];
                out[i*2048+row+r]=__float2half_rn(o[r]);
            }
        }
    }
}
extern "C" int verify_rows(const float* bank,const int* tree,float* terms,half* out,
                            int rows,int threads,cudaStream_t st){
    if(threads!=64 && threads!=128 && threads!=256)return cudaErrorInvalidConfiguration;
    if(rows==1) verifyRows<1,false><<<65536/threads,threads,0,st>>>(bank,tree,terms,out);
    else if(rows==3) verifyRows<2,true><<<32768/threads,threads,0,st>>>(bank,tree,terms,out);
    else if(rows==2) verifyRows<2,false><<<32768/threads,threads,0,st>>>(bank,tree,terms,out);
    else return cudaErrorInvalidConfiguration;
    return (int)cudaGetLastError();
}
// One launch for all 30 layers, including root-only acceptance. State
// pages are disjoint by layer. Every quad has one owner even if src==dst.
template<int L> __global__ void finishDelta(const State* states,const int* path,const int* count){
    int n=*count;
    if(n<1 || n>T)return;
    State s=states[blockIdx.y];
    const int64_t* indices=(const int64_t*)s.offsets;
    const int64_t src=indices[8],dst=indices[n-1];
    if(src<=0 || dst<=0)return;
    int quad=blockIdx.x*blockDim.x+threadIdx.x;
    int h=quad>>12, v=(quad>>5)&127, k=(quad&31)*4;
    float *bank=(float*)s.dst;
    float4 b=((const float4*)(bank+src))[quad];
    const float *terms=(const float*)s.src;
    float4 keys[L];float d[L],a[L];
    #pragma unroll
    for(int j=0;j<L;j++){
        int node=j<n?path[j]:0;
        if((unsigned)node>=T)return;
        const float *x=terms+(node*H+h)*W;
        keys[j]=*(const float4*)(x-(h&1)*W+k);
        a[j]=x[256];d[j]=x[128+v];
    }
    #pragma unroll
    for(int j=0;j<L;j++)if(j<n)b=update(mul(b,a[j]),keys[j],d[j]);
    #pragma unroll 1
    for(int j=L;j<n;++j){
        int node=path[j];
        if((unsigned)node>=T)return;
        const float *x=terms+(node*H+h)*W;
        float4 key=*(const float4*)(x-(h&1)*W+k);
        b=update(mul(b,x[256]),key,x[128+v]);
    }
    ((float4*)(bank+dst))[quad]=b;
}
extern "C" int finish_delta(int l,const State* states,int rows,const int*path,const int*count,cudaStream_t st){
    switch(l){
    #define CASE(i,t) case (i*1000+t):finishDelta<i><<<dim3(65536/t,rows),t,0,st>>>(states,path,count);break
    CASE(1,256);CASE(2,256);CASE(3,256);CASE(4,256);CASE(2,128);CASE(4,128);CASE(8,128);
    default:return -1;
    }
    return (int)cudaGetLastError();
}
