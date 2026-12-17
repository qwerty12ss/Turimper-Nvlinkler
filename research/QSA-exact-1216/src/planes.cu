#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
namespace wm=nvcuda::wmma;
using U=unsigned;
template<int B,int I> __device__ __forceinline__ U field(const U *src,int lane){
 constexpr int j=B*I/8,off=B*I%8;
 constexpr U mask=((1u<<B)-1)*0x01010101u;
 U v=src[j*32+lane]>>off;
 if constexpr(off+B>8)v=(v&(((1u<<(8-off))-1)*0x01010101u))|((src[(j+1)*32+lane]&(((1u<<(off+B-8))-1)*0x01010101u))<<(8-off));
 return v&mask;
}
template<int M,int STEP,bool REFINE> __device__ __forceinline__ void unpack(half*buf,const U*h,const U*mid,const U*low,int l){
 constexpr int L=8-M,i=STEP%8,chunk=STEP/8;
 U* dest=(U*)(buf+(STEP/2*2+l/16)*136+8*(l%16)+4*(STEP%2));
 if constexpr(!REFINE){
  U high=h[STEP*32+l],d=(field<M,i>(mid+chunk*32*M,l)<<L)|(0x01010101u<<(L-1));
  dest[0]=__byte_perm(d,high,0x5140);
  dest[1]=__byte_perm(d,high,0x7362);
 }else{
  constexpr U keep=0x10001u*(65536u-(1u<<L));
  U tail=field<L,i>(low+chunk*32*L,l);
  dest[0]=(dest[0]&keep)|__byte_perm(tail,0,0x4140);
  dest[1]=(dest[1]&keep)|__byte_perm(tail,0,0x4342);
 }
 if constexpr(STEP<15)unpack<M,STEP+1,REFINE>(buf,h,mid,low,l);
}
using Acc=wm::fragment<wm::accumulator,16,16,16,float>;
__device__ __forceinline__ void mma(half*buf,half*qs,Acc*acc){
 wm::fill_fragment(acc[0],0.f);wm::fill_fragment(acc[1],0.f);
 #pragma unroll
 for(int i=0;i<128;i+=16){
    wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> v;
    wm::load_matrix_sync(v,buf+i,136);
    #pragma unroll
    for(int j=0;j<2;j++){
        wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;
        wm::load_matrix_sync(b,qs+j*16*136+i,136);
        wm::mma_sync(acc[j],v,b,acc[j]);
    }
 }
}
template<int M> __global__ void score(const half*q,const U*hi,const U*middle,const U*low,const half*rad,const float*norm,const float*lim,float*z,U*flags,int width,int groups,int force){
 int l=threadIdx.x%32,w=threadIdx.x/32,g=4*blockIdx.x+w;
 __shared__ __align__(32) half qs[32*136];
 __shared__ __align__(32) half storage[16*136*4];
 half*buf=storage+16*136*w;
 auto h=hi+g*512,m=middle+g*64*M,t=low+g*64*(8-M);
 for(int u=threadIdx.x;u<32*16;u+=128)
    *reinterpret_cast<uint4*>(qs+(u/16)*136+8*(u%16))=*reinterpret_cast<const uint4*>(q+8*u);
 if(g<groups)unpack<M,0,false>(buf,h,m,t,l);
 __syncthreads();
 if(g>=groups)return;
 Acc acc[2];mma(buf,qs,acc);
 const int row=l/4+(l%2)*8;
 float r=__half2float(rad[16*g+row]);
 bool pass=false;
 #pragma unroll
 for(int col=0;col<4;col++){
   int idx=4*(col%2),line=col*2+(l%4)/2;
   auto &a=acc[col/2];
   float aa=a.x[idx+(l%2)*2],bb=a.x[idx+(l%2)*2+1];
   float cc=__shfl_xor_sync(0xffffffff,a.x[idx+(1-l%2)*2],1);
   float dd=__shfl_xor_sync(0xffffffff,a.x[idx+(1-l%2)*2+1],1);
   int f=(l%2)*2;
   float v=fmaxf(0,aa+r*norm[4*line+f])+fmaxf(0,bb+r*norm[4*line+f+1])+fmaxf(0,cc+r*norm[4*line+2-f])+fmaxf(0,dd+r*norm[4*line+3-f]);
   pass|=v+.002f>=lim[line];
 }
 bool need=__any_sync(0xffffffff,pass);
 if(force>0)need=true;
 if(force<0)need=false;
 if(!l)flags[g]=need;
 if(!need){
   reinterpret_cast<float4*>(z+l/4*width+16*g)[l%4]=make_float4(0.f,0.f,0.f,0.f);return;
 }
 __syncwarp();unpack<M,0,true>(buf,h,m,t,l);__syncwarp();mma(buf,qs,acc);
 #pragma unroll
 for(int col=0;col<4;col++){
   int idx=4*(col%2);auto &a=acc[col/2];
   float aa=fmaxf(0.f,a.x[idx])+fmaxf(0.f,a.x[idx+1]);
   float bb=fmaxf(0.f,a.x[idx+2])+fmaxf(0.f,a.x[idx+3]);
   float sum=((l%2)?bb:aa)+__shfl_xor_sync(0xffffffff,(l%2)?aa:bb,1);
   z[(col*2+(l%4)/2)*width+16*g+row]=sum;
 }
}
extern "C" int planes(int H,const half*q,const U*h,const U*m,const U*t,const half*r,const float*norm,const float*lo,float*z,U*mask,int width,int groups,int force,cudaStream_t st){
 #define RUN(B) score<B><<<(groups+3)/4,128,0,st>>>(q,h,m,t,r,norm,lo,z,mask,width,groups,force)
 if(H==11){RUN(3);}else{RUN(4);}
 return cudaPeekAtLastError();
}
