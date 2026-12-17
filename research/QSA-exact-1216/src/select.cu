#include <cuda_runtime.h>
#include <cstdint>
#include <cuda/atomic>
namespace qsel {
using U=unsigned;
using L=unsigned long long;
constexpr int R=8,T=256,CAP=128,BINS=512,MAXW=137088,WORDS=(MAXW+31)/32;
constexpr U FULL=0xffffffff;
struct Counts {U h[BINS],at,done,high;};
struct Work {
 Counts hist[R];
 U ids[R][CAP];
 U flags[R][WORDS];
 L pairs[R][CAP];
};
static_assert(sizeof(Work)<=524416);
static_assert(sizeof(Work::hist)==4120*4);
__device__ __forceinline__ int visible(int n,int rank,int width){
 if(rank>=0)n=(n/1152)*576+max(0,min(576,n%1152-rank*576));
 return min(width,max(n,0));
}
__device__ __forceinline__ U key(float f){return f>0?__float_as_uint(f):0;}
__device__ __forceinline__ U bin(float f){return __float2uint_rd(fminf(511.f,fmaxf(0.f,f*4.f)));}
__device__ __forceinline__ U scan(U a){
 for(int i=1;i<32;i*=2){U b=__shfl_up_sync(FULL,a,i);if((threadIdx.x&31)>=i)a+=b;}
 return a;
}
template<int THREADS> __device__ __forceinline__ U prefix(U w,U*sm){
 const int t=threadIdx.x,l=t&31,warp=t>>5;
 U s=scan(w);
 if(l==31)sm[warp]=s;
 __syncthreads();
 if(warp==0){
   U r=scan(l<THREADS/32?sm[l]:0);
   if(l<THREADS/32)sm[l]=r;
 }
 __syncthreads();
 return s-w+(warp?sm[warp-1]:0);
}
template<int P> __global__ void histogram(const float *z,const int*vis,Work*w,int width,int rank){
 __shared__ U h[BINS];
 int t=threadIdx.x,r=blockIdx.y,n=visible(vis[r],rank,width);
 z+=size_t(r)*width;
 h[t]=h[t+T]=0;
 __syncthreads();
 for(int i=(blockIdx.x*T+t)*4;i<n;i+=P*T*4){
  float4 a=*reinterpret_cast<const float4*>(z+i);
  atomicAdd(h+bin(a.x),1);
  if(i+1<n)atomicAdd(h+bin(a.y),1);
  if(i+2<n)atomicAdd(h+bin(a.z),1);
  if(i+3<n)atomicAdd(h+bin(a.w),1);
 }
 __syncthreads();
 U a=h[t],b=h[t+T];if(a)atomicAdd(w->hist[r].h+t,a);if(b)atomicAdd(w->hist[r].h+t+T,b);
}
__device__ __forceinline__ int full_id(int x,int rank){return rank<0?x:(2*(x/576)+rank)*576+x%576;}
__device__ __forceinline__ void output(void*out,int r,int rank,int dst,int id,U k){
 if(rank<0)reinterpret_cast<int*>(out)[r*512+dst]=id;
 else reinterpret_cast<L*>(out)[r*512+dst]=(L(k)<<32)|(FULL-U(full_id(id,rank)));
}
// Fallback for a long boundary. Refine the positive FP32 key, then take tied indices from the left.
__device__ __noinline__ void radix(const float*z,void*out,int r,int rank,int n,U*tmp,U*offsets,U*meta){
 int t=threadIdx.x;
 U chosen=0,mask=0,need=min(n,512);
 if(n<=512){
   for(int i=t;i<512;i+=T){
    if(i<n)output(out,r,rank,i,i,key(z[i]));
    else if(rank<0)reinterpret_cast<int*>(out)[r*512+i]=-1;
    else reinterpret_cast<L*>(out)[r*512+i]=0;
   }
   return;
 }
 for(int shift=24;shift>=0;shift-=8){
  tmp[t]=0;__syncthreads();
  for(int i=t;i<n;i+=T){
   U x=key(z[i]);if((x&mask)==chosen)atomicAdd(tmp+((x>>shift)&255),1);
  }
  __syncthreads();
  U v=tmp[255-t],b=prefix<T>(v,offsets);
  if(b<need&&b+v>=need){meta[0]=255-t;meta[1]=need-b;}
  __syncthreads();
  chosen|=meta[0]<<shift;mask|=255u<<shift;need=meta[1];__syncthreads();
 }
 int start=0;
 for(int i=0;i<n;i+=T){
  U x=i+t<n?key(z[i+t]):0;
  bool eq=i+t<n&&x==chosen;
  U tie=prefix<T>(eq,offsets);
  U delta=offsets[T/32-1];__syncthreads();
  bool pass=i+t<n&&(x>chosen||(eq&&tie<need));
  U off=prefix<T>(pass,offsets);
  if(pass)output(out,r,rank,start+off,i+t,x);
  start+=offsets[T/32-1];need-=min(need,delta);__syncthreads();
 }
}
template<int P,bool EMIT,int CH=1>
__global__ void compact(const float*z,const int*vis,void*out,Work*w,int width,int rank){
 const int r=blockIdx.y,t=threadIdx.x,l=t&31,n=visible(vis[r],rank,width),words=(n+31)/32;
 Counts* row=&w->hist[r];z+=size_t(r)*width;
 __shared__ U meta[8],off[T/32];
 __shared__ U values[CAP],indices[CAP];
 __shared__ U bits[WORDS];
 if(n<=512){if(!blockIdx.x)radix(z,out,r,rank,n,bits,off,meta);return;}
 float tile[CH];
 // First score loads are independent of prefix reduction.
 const int begin_tile=blockIdx.x*T+t;
 if constexpr(CH>1){
  #pragma unroll
  for(int j=0;j<CH;j++){int i=begin_tile+j*P*T;tile[j]=i<n?z[i]:0.f;}
 }
 // Each thread covers two consecutive bins, descending by score.
 const U idx=510-t*2;U a=row->h[idx+1],b=row->h[idx],p=prefix<T>(a+b,off);
 if(p<512&&p+a+b>=512){
   const bool top=p+a>=512;
   meta[0]=idx+top;meta[1]=top?a:b;meta[2]=512-p-(top?0:a);
 }
 __syncthreads();
 U tb=meta[0],count=meta[1],need=meta[2];
 if(count>CAP){if(!blockIdx.x)radix(z,out,r,rank,n,bits,off,meta);return;}
 for(int offset=blockIdx.x*T;offset<n;offset+=P*T*CH){
  if(CH==1||offset!=blockIdx.x*T){
   #pragma unroll
   for(int j=0;j<CH;j++){int i=offset+t+j*P*T;tile[j]=i<n?z[i]:0.f;}
  }
  #pragma unroll
  for(int j=0;j<CH;j++){
   int base=offset+j*P*T;
   if(base>=n)break;
   int i=base+t; U q=bin(tile[j]);
   U mask=__ballot_sync(FULL,i<n&&q>tb),eq=__ballot_sync(FULL,i<n&&q==tb);
   if(EMIT&&rank>=0){
    if(mask){
     U start=0;
     if(!l)start=atomicAdd(&row->high,__popc(mask));
     start=__shfl_sync(FULL,start,0);
     if((mask>>l)&1)output(out,r,rank,start+__popc(mask&((1u<<l)-1)),i,key(CH==1?z[i]:tile[j]));
    }
   }else if(!l&&i<n)w->flags[r][i/32]=mask;
   if(eq){
     U start=0;
     if(!l)start=atomicAdd(&row->at,__popc(eq));
     start=__shfl_sync(FULL,start,0);
     if((eq>>l)&1){
      U at=start+__popc(eq&((1u<<l)-1));
      if constexpr(CH==1)w->ids[r][at]=i;
      else w->pairs[r][at]=(L(key(tile[j]))<<32)|U(i);
     }
   }
   }
 }
 __syncthreads();
 if(t==0)meta[3]=cuda::atomic_ref<U,cuda::thread_scope_device>(row->done).fetch_add(1,cuda::memory_order_acq_rel)+1;
 __syncthreads();
 if(meta[3]!=P)return;
 if(!EMIT||rank<0)for(int i=t;i<words;i+=T)bits[i]=w->flags[r][i];
 if(t<count){
  if constexpr(CH==1){unsigned x=w->ids[r][t];indices[t]=x;values[t]=key(z[x]);}
  else {L pair=w->pairs[r][t];indices[t]=U(pair);values[t]=U(pair>>32);}
 }
 __syncthreads();
 // Full precision and original index compare only within the boundary bin.
 for(int i=t/8;i<count;i+=T/8){
  U self=values[i],id=indices[i],better=0;
  for(int j=t%8;j<count;j+=8){
    U a=values[j];better+=a>self||(a==self&&indices[j]<id);
  }
  for(int m=4;m;m>>=1)better+=__shfl_xor_sync(255u<<(l&24),better,m,8);
  if(!(t&7)&&better<need){
     if(EMIT&&rank>=0)output(out,r,rank,512-need+better,id,self);
     else atomicOr(bits+id/32,1u<<(id&31));
   }
 }
 __syncthreads();
 if(EMIT&&rank>=0)return;
 const int span=(words+T-1)/T,begin=t*span,end=min(words,begin+span);
 U ct=0;
 for(int j=begin;j<end;j++)ct+=__popc(bits[j]);
 U pos=prefix<T>(ct,off);
 for(int j=begin;j<end;j++){
  U mask=bits[j];while(mask){
   U i=j*32+__ffs(mask)-1;
   output(out,r,rank,pos++,i,rank<0?0:key(z[i]));
   mask&=mask-1;
  }
 }
}
}
extern "C" int select_exact(const float*z,const int*vis,void*out,void*space,int width,int rank,int mode,cudaStream_t st){
 using namespace qsel;
 if(width>MAXW||width%4||rank < -1||rank>1||width<=0)return -1;
 Work*w=(Work*)space;
 if(mode<6){cudaError_t e=cudaMemsetAsync(w,0,sizeof(w->hist),st);if(e)return e;}
 #define RUN(P,EMIT) histogram<P><<<dim3(P,8),T,0,st>>>(z,vis,w,width,rank);compact<P,EMIT><<<dim3(P,8),T,0,st>>>(z,vis,out,w,width,rank)
 switch(mode){
 case 0: {RUN(16,false);}break;
 case 1: {RUN(32,false);}break;
 case 2: {RUN(8,false);}break;
 case 3: {RUN(16,true);}break;
 case 4: {RUN(32,true);}break;
 case 5: {RUN(8,true);}break;
 case 6: compact<16,true><<<dim3(16,8),T,0,st>>>(z,vis,out,w,width,rank);break;
 case 7: compact<32,true><<<dim3(32,8),T,0,st>>>(z,vis,out,w,width,rank);break;
 case 11:
 case 8: compact<16,true,4><<<dim3(16,8),T,0,st>>>(z,vis,out,w,width,rank);break;
 case 9: compact<16,true,8><<<dim3(16,8),T,0,st>>>(z,vis,out,w,width,rank);break;
 case 10: compact<16,true,16><<<dim3(16,8),T,0,st>>>(z,vis,out,w,width,rank);break;
 default:return -1;
 }
 return cudaPeekAtLastError();
}
#include "fused.cuh"
extern "C" int fused(const half*q,const half*k,const int*t,const int*v,float*z,const half*keys,const int*pos,const int*tree,
                    int width,int qr,int qh,int kb,int page,int rank,int order,int mode,cudaStream_t st,void*space){
 if(page!=576||width%576||width<=0||width>qsel::MAXW||qr!=4*qh||qh%8||kb%8||rank < -1||rank>1||order!=0)return -1;
 auto w=reinterpret_cast<qsel::Work*>(space);if(mode!=11){auto e=cudaMemsetAsync(w,0,sizeof(w->hist),st);if(e)return e;}
 #define SCORE(SHARD) score19<SHARD,4,1,1,1,1,2,1><<<(width+63)/64+2,128,0,st>>>(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,order,w)
 if(rank<0){SCORE(false);}else{SCORE(true);}
 return cudaPeekAtLastError();
}

// Based on H6 offsets.cu, same signed 64-bit addressing.
#include <cuda_runtime.h>
#include <stdint.h>
struct D {const int64_t *in;int64_t *out;int64_t s0,s1;unsigned page;};
__global__ void three_exact(D a,D b,D c,int* counters){
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<4120)counters[t]=0;
    if(t>=24)return;
    const D d=t<8?a:(t<16?b:c);
    unsigned i=t&7;
    int64_t x=d.in[i], result=-1;
    if(x>=0){
        // Capacity checked by caller. Preserve the integer domain for large indices.
        const unsigned p=d.page;
        const int64_t q=(uint64_t(x)<=0xffffffffULL)?(unsigned(x)/p):(x/p);
        result=q*d.s0+(x-q*p)*d.s1;
    }
    d.out[i]=result;
}
extern "C" int prepare_exact(D a,D b,D c,int* counters,cudaStream_t st) {
    if(!counters||!a.page||!b.page||!c.page)return -1;
    three_exact<<<17,256,0,st>>>(a,b,c,counters);
    return int(cudaPeekAtLastError());
}

// Graph-capture API. Call prepare_exact once on the same live workspace and stream when precleared is true.
extern "C" int run_exact(const half*q,const half*k,const int*t,const int*v,float*z,const half*keys,const int*pos,const int*tree,
                    int width,int qr,int qh,int kb,int page,int rank,int precleared,void*out,void*space,cudaStream_t st){
 if(!q||!k||!t||!v||!z||!keys||!pos||!tree||!out||!space)return -1;
 if(precleared!=0&&precleared!=1)return -1;
 int mode=precleared?11:8;
 int e=fused(q,k,t,v,z,keys,pos,tree,width,qr,qh,kb,page,rank,0,mode,st,space);
 return e?e:select_exact(z,v,out,space,width,rank,mode,st);
}
