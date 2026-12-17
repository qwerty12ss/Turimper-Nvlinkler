// Read-only HiDraft-style overlay on DFlash2, single request TP2.
// Host pages are private for each GPU. Only prefill K/V go to the page store.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
constexpr int CAP=524288, PAGES=CAP/32, SLOT=512;
struct State {
 int mode,prompt,layer,steps,written,selected,missed,fetches;
 int page[16],indices[512],count;
 unsigned mask[PAGES];
};
extern "C" int bytes11(){return sizeof(State);}
__global__ void store11(State *s,uint4 *dst,const int64_t *pos,
                        const uint4 *k,const uint4 *v,int n){
 int token=blockIdx.x,layer=threadIdx.x/32,lane=threadIdx.x%32;
 if(!s->mode||token>=n)return;
 auto p=pos[token];
 if(p<0||p>=CAP||p>=s->prompt)return;
 // 16 uint4 for K, 16 for V, contiguous 256 halves per layer.
 int at=(layer*n+token)*16+(lane&15);
 dst[(int(p)*5+layer)*32+lane]=lane<16?k[at]:v[at];
 if(!threadIdx.x){
    atomicOr(&s->mask[p/32],1u<<(p%32));
    atomicAdd(&s->written,1);
 }
}
extern "C" int save11(State *s,uint4 *dst,const int64_t *pos,const uint4 *k,const uint4 *v,int n,cudaStream_t q) {
 store11<<<n,160,0,q>>>(s,dst,pos,k,v,n);
 return cudaGetLastError();
}
__global__ void observe11(State *s,const int* ix){
 // Index root is always confirmed. Capture layer #5, also during graph replay.
 __shared__ int layer;
 int i=threadIdx.x;
 if(i==0)layer=s->layer++%10;
 __syncthreads();
 if(layer==4 && s->mode)s->indices[i]=ix[i];
}
extern "C" int note11(State *s,const int *ix,cudaStream_t q) {
 observe11<<<1,512,0,q>>>(s,ix);
 return cudaGetLastError();
}
__global__ void choose11(State*s,const int* seq){
 int i=threadIdx.x;
 int context=seq[0]-8;
 if(i==0)s->count=0;
 if(!s->mode||s->layer<5||context<4096||context<s->prompt)return;
 // 512 candidate groups vote into open-addressed 32-token page histogram.
 __shared__ int keys[1024],units[1024],winner[16],sel[16],valid;
 keys[i]=keys[i+512]=-1;
 units[i]=units[i+512]=0;
 if(!i)valid=0;
 __syncthreads();
 int b=s->indices[i];
 int page=b>=0?b>>3:-1;
 if(s->mode==3)page=(context-4096)/32-1-i; // deterministic near control
 if(s->mode==4)page=int((uint32_t(i)*2654435761u+uint32_t(context>>5)*17u)%uint32_t(PAGES));
 if(page>=0 && page<PAGES && page*32+31<context-2047 && s->mask[page]==0xffffffffu){
    int h=(page*1999)&1023;
    while(true){
        int old=atomicCAS(keys+h,-1,page);
        if(old==-1||old==page)break;
        h=(h+1)&1023;
    }
    atomicAdd(units+h,1);
 }
 __syncthreads();
 int a=(units[i]<<15)+(keys[i]+1);
 int c=(units[i+512]<<15)+(keys[i+512]+1);
 int limit=s->mode==2?16:(s->mode==5?4:8);
 for(int k=0;k<limit;k++){
    int best=max(a,c);
    for(int j=16;j;j>>=1)best=max(best,__shfl_xor_sync(0xffffffff,best,j));
    if(i%32==0)winner[i/32]=best;
    __syncthreads();
    if(i==0){
        int val=0;
        for(int w=0;w<16;w++)val=max(val,winner[w]);
        if(val)sel[valid++]=val;
        winner[0]=val;
    }
    __syncthreads();
    int z=winner[0];
    if(a==z)a=0;
    if(c==z)c=0;
    __syncthreads();
 }
 if(i==0){
    for(int i=0;i<valid;i++){
        int id=(sel[i]&32767)-1;
        int j=i;
        while(j&&s->page[j-1]>id){s->page[j]=s->page[j-1];j--;}
        s->page[j]=id;
    }
    s->count=valid*32;
    s->steps++;
    s->selected+=valid;
    s->missed+=valid==0;
    s->fetches+=valid*32;
 }
}
template<class T> __global__ void gather11(State*s,const half *src,half* bank,
                                            const T* rope,const int* seq,int rows){
 int u=blockIdx.x,layer=threadIdx.x/64,lane=threadIdx.x%64;
 if(u>=s->count)return;
 int virtual_pos=seq[0]-8-2047+u;
 if(virtual_pos<0||virtual_pos>=rows)return;
 int logical_pos=s->page[u/32]*32+(u%32);
 const half *in=src+(logical_pos*5+layer)*256;
 half *dst=bank+(layer*SLOT+u)*256;
 float c=float(rope[virtual_pos*128+lane]),sn=float(rope[virtual_pos*128+64+lane]);
 float x=float(in[lane]),y=float(in[lane+64]);
 dst[lane]=__float2half(x*c-y*sn);
 dst[lane+64]=__float2half(y*c+x*sn);
 dst[lane+128]=in[lane+128];
 dst[lane+192]=in[lane+192];
}
extern "C" int get11(State *s,const half *src,half *bank,const void* rope,
                    const int* seq,int rows,int width,cudaStream_t q){
 choose11<<<1,512,0,q>>>(s,seq);
 if(width==2)gather11<<<512,320,0,q>>>(s,src,bank,(const half*)rope,seq,rows);
 else gather11<<<512,320,0,q>>>(s,src,bank,(const float*)rope,seq,rows);
 return cudaGetLastError();
}

