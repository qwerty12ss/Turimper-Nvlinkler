// Independent K7 training records and a replicated rank-8 transform at MLP output.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <cmath>

struct alignas(16) Example {
    int n, anchor, path[8], gold[8], stamp, pad;
    int ids[7*16];
    float unary[7*16];
    half h[7*2048], teacher[8*2048], y[8*2048], coef[8*256];
    float state[8*2048];
    half x[8*2048], pre[8*256];
    short r[8*2048];half attention[8*2048];
};
static_assert(sizeof(Example)==267216 && offsetof(Example,state)==99280);
struct alignas(16) Params {
    int bits, pad[3];
    half A[8*2048]; // transposed at publication
    half B[8*2048];
};
static_assert(sizeof(Params)==65552);
__device__ __forceinline__ float reduce_warp(float val){
    #pragma unroll
    for(int k=16;k;k>>=1)val+=__shfl_down_sync(0xffffffff,val,k);
    return val;
}
__global__ void inner(const half* x,const Params* p,float* z){
    if(!(p->bits&4))return;
    __shared__ float part[8];
    const int row=blockIdx.x/8, r=blockIdx.x%8, lane=threadIdx.x;
    float val=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        int col=i*256+lane;
        val=fmaf(__half2float(x[2048*row+col]),__half2float(p->A[2048*r+col]),val);
    }
    val=reduce_warp(val);
    if(!(lane&31))part[lane>>5]=val;
    __syncthreads();
    if(lane<32){
        val=reduce_warp(lane<8?part[lane]:0.f);
        if(!lane)z[blockIdx.x]=val*0.3535533905932738f;
    }
}
__global__ void apply_down(const half* x,const half* delta,int pitch,half* y,const Params* p,
                           const float* z,Example* data,const float* scales){
    int i=blockIdx.x*128+threadIdx.x,row=i>>11,col=i&2047;
    int bits=p->bits;
    half src=x[i];
    if(data && (bits&510)){
        data->y[i]=scales?__float2half_rn(__half2float(src)*(scales[row]/256.f)):src;
        if(col<256)data->coef[row*256+col]=delta[row*pitch+col];
    }
    if(bits&4){
        float extra=0;
        #pragma unroll
        for(int k=0;k<8;k++)extra=fmaf(z[row*8+k],__half2float(p->B[k*2048+col]),extra);
        float v=__half2float(src)+extra;
        // Never introduce a nonfinite value into the residual.
        y[i]=isfinite(v)&&fabsf(v)<=65504.f?__float2half_rn(v):src;
    }else y[i]=src;
}
__global__ void keep_norm(Example* data,const Params* p,const void* s,const half* h,int packed){
    int bits=p->bits;
    if(!bits)return;
    int i=blockIdx.x*256+threadIdx.x;
    if(bits&510)data->state[i]=packed?__uint_as_float(unsigned(((const unsigned short*)s)[i])<<16):((const float*)s)[i];
    if(i<7*2048)data->h[i]=h[i+2048];
}
__global__ void keep_top(Example* data,const Params* p,const int* ids,const float* unary,const void* anchor,int width){
    int i=threadIdx.x;
    if(!p->bits)return;
    if(i<112){
        data->ids[i]=ids[i];
        data->unary[i]=unary[i];
    }
    if(!i){
        data->anchor=width==8?int(*(const long long*)anchor):*(const int*)anchor;
        data->stamp=2207;
    }
}
__global__ void feedback(Example* data,const int* ids,const int* path,const int* count,
                         const half* teacher){
    int i=blockIdx.x*256+threadIdx.x;
    if(teacher)data->teacher[i]=teacher[i];
    if(!i){data->n=*count;data->pad=0;}
    if(i<8){
        data->gold[i]=ids[i];
        data->path[i]=path[i];
    }
}

extern "C" int down22(const half* x,const half* co,int pitch,half* y,const Params* p,float* z,
                     Example* data,const float* scales,cudaStream_t stream){
    inner<<<64,256,0,stream>>>(x,p,z);
    apply_down<<<128,128,0,stream>>>(x,co,pitch,y,p,z,data,scales);
    return cudaGetLastError();
}
extern "C" int norm22(Example* data,const Params* p,const void* s,const half* h,int packed,cudaStream_t stream){
    keep_norm<<<64,256,0,stream>>>(data,p,s,h,packed);
    return cudaGetLastError();
}
extern "C" int top22(Example* data,const Params* p,const int* ids,const float* unary,
                    const void* anchor,int width,cudaStream_t stream){
    keep_top<<<1,128,0,stream>>>(data,p,ids,unary,anchor,width);
    return cudaGetLastError();
}
extern "C" int emit22(Example* data,const int* ids,const int* path,const int* count,
                      const half* teacher,void* host,cudaStream_t stream){
    feedback<<<teacher?64:1,256,0,stream>>>(data,ids,path,count,teacher);
    cudaError_t e=cudaGetLastError();
    if(e!=cudaSuccess)return (int)e;
    return cudaMemcpyAsync(host,data,teacher?sizeof(Example):offsetof(Example,teacher),cudaMemcpyDeviceToHost,stream);
}
// Store the verified record while all its sources are live. Each block copies a contiguous span.
__global__ void store22(const Example* data,const int* ids,const int* path,const int* count,
                        const half* teacher,Example* out,int width){
    constexpr int pitch=sizeof(int4);
    int q=blockIdx.x*128+threadIdx.x;
    int word=q*pitch;
    if(word>=width)return;
    if(word<80){
        if(!q){
            out->n=*count;out->anchor=data->anchor;
            out->stamp=data->stamp;out->pad=0;
            #pragma unroll
            for(int i=0;i<8;i++){out->path[i]=path[i];out->gold[i]=ids[i];}
        }
        return;
    }
    const int4* src=reinterpret_cast<const int4*>(data);
    int4 v;
    if(word>=offsetof(Example,teacher) && word<offsetof(Example,y))
        v=reinterpret_cast<const int4*>(teacher)[q-int(offsetof(Example,teacher)/pitch)];
    else v=src[q];
    reinterpret_cast<int4*>(out)[q]=v;
}
extern "C" int store_window22(const Example* data,const int* ids,const int* path,const int* count,
                            const half* teacher,Example* dst,int width,cudaStream_t stream){
    store22<<<(width+2047)/2048,128,0,stream>>>(data,ids,path,count,teacher,dst,width);
    return cudaGetLastError();
}

__global__ void keep_input22(Example *data,const Params *p,const half* x,const half* d){
    if(!(p->bits&504))return;
    int i=blockIdx.x*256+threadIdx.x;
    data->x[i]=x[i];
    if(i<2048)data->pre[i]=d[(i/256)*512+(i%256)];
}
extern "C" int pre22(Example* data,const Params* p,const half* x,const half* d,cudaStream_t stream){
    keep_input22<<<64,256,0,stream>>>(data,p,x,d);
    return cudaGetLastError();
}

__global__ void keep_attention22(const Params* p,Example* data,const half* out,const short* state){
    if(!(p->bits&192))return;
    int i=blockIdx.x*256+threadIdx.x;
    data->r[i]=state[i];data->attention[i]=out[i];
}
__global__ void gating22(const Params* p,const half* gains,half* gu,int rank){
    if(!(p->bits&256))return;
    int i=blockIdx.x*256+threadIdx.x;
    int col=i%6144;
    int pos=col+rank*3072+(col>=3072?3072:0);
    float v=__half2float(gu[i])*__half2float(gains[pos]);
    if(isfinite(v)&&fabsf(v)<=65504.f)gu[i]=__float2half_rn(v);
}
extern "C" int att22(const Params* p,Example* data,const half* out,const short* state,cudaStream_t stream){
    keep_attention22<<<64,256,0,stream>>>(p,data,out,state);
    return cudaGetLastError();
}
extern "C" int gate22(const Params* p,const half* gains,half* gu,int rank,cudaStream_t stream){
    gating22<<<192,256,0,stream>>>(p,gains,gu,rank);
    return cudaGetLastError();
}
