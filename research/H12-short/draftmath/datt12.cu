// H12 / DFlash2 K7 / SM75. Preserve every arithmetic edge of the Triton loop.
// Non-approximate selection is essential. MMA is *not* numerically equivalent to
// this particular baseline, which lowers tl.dot to a chain of scalar FMAs.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math_constants.h>
using H=__half;
#define D __device__ __forceinline__
constexpr unsigned FULL=0xffffffffu;
constexpr int TILES=130;
struct Args {
 const H *q, *k, *v;
 const int *pages, *lens, *starts;
 float *out, *mx, *sum, *scratch;
 int page, pitch, step, qpitch, qhead;
 float scale;
};
D float exp_native(float x) {
 // Match ex2.approx.f32 (no FTZ) applied to (x * log2(e)).
 float out;
 asm("ex2.approx.f32 %0,%1;" : "=f"(out) : "f"(__fmul_rn(x,__uint_as_float(0x3fb8aa3b))));
 return out;
}
D float get_max(float x) {
 #pragma unroll
 for(int t=8;t>0;t>>=1)x=fmaxf(x,__shfl_xor_sync(FULL,x,t));
 return x;
}
D float get_sum(float x) {
 #pragma unroll
 for(int t=8;t>0;t>>=1)x=__fadd_rn(x,__shfl_xor_sync(FULL,x,t));
 return x;
}
D long long phys(const Args &a,int z) {
 const int page=z/a.page;
 return (long long)a.pages[page]*a.pitch+(z-page*a.page)*a.step;
}
D const H *rowq(const Args &a,int row) {
 return a.q+(row>>3)*a.qpitch+(row&7)*a.qhead;
}
struct Range {
 int lo,end,first,stop,start;
 D bool full(const Args &a,int group,int& qsize){
    qsize=a.starts[1];
    if(group*2>=qsize || *a.lens<=0)return false;
    lo=*a.lens-qsize+2*group;
    end=min(lo+2,*a.lens);
    start=max(0,lo-2047)>>4;
    first=start;
    stop=(end+15)>>4;
    return true;
 }
 D bool segment(const Args &a,int group,int seg,int& qsize){
    if(!full(a,group,qsize))return false;
    int n=*a.lens;
    if(n>2048){
       int total=stop-start;
       first=start+total*seg/16;
       stop=start+total*(seg+1)/16;
    }else{
       int nt=(n+255)/256;
       if(seg*nt*16>=n)return false;
       first=seg*nt; stop=min(stop,(seg+1)*nt);
    }
    return true;
 }
};
D uint4 z4(){return make_uint4(0,0,0,0);}
D uint4 g4(const H *p){return *reinterpret_cast<const uint4*>(p);}
D float hx(unsigned a,int j){return __half2float(__ushort_as_half((a>>((j&1)*16))&0xffff));}
D float get4(uint4 v,int j){
   unsigned a=j<4?(j<2?v.x:v.y):(j<6?v.z:v.w);
   return hx(a,j);
}
D float dot8(float t,uint4 u,uint4 v){
 #pragma unroll
 for(int j=0;j<8;j++)t=__fmaf_rn(get4(u,j),get4(v,j),t);
 return t;
}
D float score(const Args &a,float raw,int qpos,int kpos) {
 return kpos<=qpos && kpos>qpos-2048 ? __fmaf_rn(raw,a.scale,0.f) : -CUDART_INF_F;
}
struct Partial {
 float mx,sum,val[8];
 D void clear(){
    mx=-CUDART_INF_F;sum=1.f;
    #pragma unroll
    for(int i=0;i<8;i++)val[i]=0.f;
 }
 D float normalize(float s){
    float prev=mx;
    mx=fmaxf(mx,get_max(s));
    float safe=mx>-CUDART_INF_F?mx:0.f;
    float p=exp_native(__fsub_rn(s,safe));
    float alpha=exp_native(__fsub_rn(prev,safe));
    sum=__fmaf_rn(sum,alpha,get_sum(p));
    #pragma unroll
    for(int i=0;i<8;i++)val[i]=__fmul_rn(val[i],alpha);
    return __half2float(__float2half_rn(p));
 }
 D void accumulate(int offset,float p,uint4 v){
    float w=__shfl_sync(FULL,p,offset,16);
    #pragma unroll
    for(int i=0;i<8;i++)val[i]=__fmaf_rn(get4(v,i),w,val[i]);
 }
 D void save(const Args &a,int row,int seg,int lane){
    int idx=row*16+seg;
    if(!lane){a.mx[idx]=mx;a.sum[idx]=sum;}
    auto d=reinterpret_cast<float4*>(a.out+idx*128+lane*8);
    d[0]=make_float4(val[0],val[1],val[2],val[3]);
    d[1]=make_float4(val[4],val[5],val[6],val[7]);
 }
 template<int B>
 D void pv(const H* v,int stride,int start,Range r,int lane,float s){
    // Loads are intentionally scheduled in batches. The P x V reductions keep
    // the original order; only memory traffic/latency hiding may change.
    uint4 tile[B];
    #pragma unroll
    for(int i=0;i<B;i++)tile[i]=g4(v+i*stride+lane*8);
    float p=normalize(s);
    #pragma unroll
    for(int base=0;base<16;base+=B){
       uint4 pending[B];
       if(base+B<16){
          #pragma unroll
          for(int i=0;i<B;i++)pending[i]=g4(v+(base+B+i)*stride+lane*8);
       }
       #pragma unroll
       for(int i=0;i<B;i++){
          int z=start+base+i;
          accumulate(base+i,p,z<r.end && z>r.lo-2048?tile[i]:z4());
       }
       if(base+B<16){
          #pragma unroll
          for(int i=0;i<B;i++)tile[i]=pending[i];
       }
    }
 }
};
// One or two tiles of 16 keys and 16 queries per CTA. Read globally in
// 128-bit transactions and transpose the order of small chunks in shared.
template<int K,int NR>
__global__ void dot_qk(Args a){
    int g=blockIdx.y,tile=blockIdx.x*K;
    Range r; int qsize;
    if(!r.full(a,g,qsize)||r.start+tile>=r.stop)return;
    const int th=threadIdx.x;
    const int row0=th>>4,lane=th&15;
    constexpr int N=256/NR;
    __shared__ uint4 qs[16][16];
    __shared__ uint4 ks[K][16][16];
    #pragma unroll
    for(int i=0;i<NR;i++){
       int row=row0+i*N/16, absrow=g*16+row;
       qs[lane][row]=(absrow>>3)<qsize ? g4(rowq(a,absrow)+lane*8):z4();
    }
    #pragma unroll
    for(int k=0;k<K;k++){
       int pos=(r.start+tile+k)*16;
       const H *src=pos<r.end?a.k+phys(a,pos):nullptr;
       #pragma unroll
       for(int i=0;i<NR;i++){
          int row=row0+i*N/16;
          ks[k][lane][row]=pos<r.end?g4(src+row*a.step+lane*8):z4();
       }
    }
    __syncthreads();
    float logits[NR][K]={};
    #pragma unroll
    for(int head=0;head<16;head++){
       uint4 u[NR],v[K];
       #pragma unroll
       for(int i=0;i<NR;i++)u[i]=qs[head][row0+i*N/16];
       #pragma unroll
       for(int k=0;k<K;k++)v[k]=ks[k][head][lane];
       #pragma unroll
       for(int j=0;j<8;j++){
          #pragma unroll
          for(int i=0;i<NR;i++){
             float q=get4(u[i],j);
             #pragma unroll
             for(int k=0;k<K;k++)logits[i][k]=__fmaf_rn(q,get4(v[k],j),logits[i][k]);
          }
       }
    }
    #pragma unroll
    for(int k=0;k<K;k++){
       if(r.start+tile+k>=r.stop)continue;
       #pragma unroll
       for(int i=0;i<NR;i++){
          int row=row0+i*N/16;
          a.scratch[((g*TILES+tile+k)*16+row)*16+lane]=
              score(a,logits[i][k],r.lo+(row>>3),(r.start+tile+k)*16+lane);
       }
    }
}
template<int R,int B>
__global__ void attention_pv(Args a) {
    int seg=blockIdx.x, row=blockIdx.y*R+(threadIdx.x>>4),g=row/16;
    Range r; int qsize;
    if(!r.segment(a,g,seg,qsize))return;
    if(row/8>=qsize)return;
    int lane=threadIdx.x&15;
    Partial st;st.clear();
    #pragma unroll 1
    for(int t=r.first;t<r.stop;t++){
       float s=a.scratch[((g*TILES+t-r.start)*16+(row&15))*16+lane];
       st.pv<B>(a.v+phys(a,t*16),a.step,t*16,r,lane,s);
    }
    st.save(a,row,seg,lane);
}
template<int R,int B,bool SHARED>
__global__ void attention_all(Args a) {
    int seg=blockIdx.x, row=blockIdx.y*R+(threadIdx.x>>4),g=row/16;
    Range r;int qsize;
    if(!r.segment(a,g,seg,qsize))return;
    int lane=threadIdx.x&15;
    uint4 qs[16];
    #pragma unroll
    for(int j=0;j<16;j++)qs[j]=(row/8<qsize)?g4(rowq(a,row)+8*j):z4();
    __shared__ uint4 sk[16][16];
    Partial st;st.clear();
    #pragma unroll 1
    for(int t=r.first;t<r.stop;t++){
        int pos=t*16;
        long long cur=phys(a,pos);
        float x=0.f;
        if(SHARED){
           #pragma unroll
           for(int j=0;j<16;j+=R){
              int i=(threadIdx.x>>4)+j;
              sk[lane][i]=g4(a.k+cur+i*a.step+lane*8);
           }
           __syncthreads();
        }
        #pragma unroll
        for(int j=0;j<16;j++){
           uint4 key=SHARED? sk[j][lane]:g4(a.k+cur+lane*a.step+j*8);
           x=dot8(x,qs[j],key);
        }
        if(SHARED)__syncthreads();
        float s=score(a,x,r.lo+((row&15)>>3),pos+lane);
        st.pv<B>(a.v+cur,a.step,pos,r,lane,s);
    }
    if(row/8<qsize)st.save(a,row,seg,lane);
}
extern "C" int att12(int variant,const H* q,const H *k,const H *v,const int *pages,const int *lens,const int *starts,
                     float *out,float *mx,float *sum,float *scratch,int page,int pitch,int step,int qpitch,int qhead,
                     float scale,cudaStream_t stream){
    const Args a={q,k,v,pages,lens,starts,out,mx,sum,scratch,page,pitch,step,qpitch,qhead,scale};
    if(page<=0||page%16||page>16384||step<128||step%8||pitch%8||qpitch%8||qhead%8)return -4;
#define ALL(R,B,S) attention_all<R,B,S><<<dim3(16,64/R),16*R,0,stream>>>(a)
#define SPLIT(K,NR,R,B) dot_qk<K,NR><<<dim3(TILES/K,4),256/NR,0,stream>>>(a);attention_pv<R,B><<<dim3(16,64/R),16*R,0,stream>>>(a)
    switch(variant){
      case 0:ALL(8,4,true);break;
      case 1:ALL(4,4,true);break;
      case 2:ALL(8,4,false);break;
      case 3:SPLIT(2,2,4,4);break;
      case 4:SPLIT(1,2,4,4);break;
      case 5:SPLIT(2,2,8,4);break;
      case 6:SPLIT(2,2,8,8);break;
      case 7:SPLIT(2,4,8,4);break;
      case 8:SPLIT(1,4,8,4);break;
      case 9:SPLIT(2,1,8,4);break;
      default:return -1;
    }
    return (int)cudaPeekAtLastError();
}
