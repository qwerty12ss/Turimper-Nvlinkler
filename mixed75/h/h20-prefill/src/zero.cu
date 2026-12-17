#include <cuda_runtime.h>
#include <cuda_fp16.h>
union V20 {uint4 u;half v[8];__device__ V20(){}};
template<int NT,int T> __global__ void silu20(const uint4*x,uint4*y,const int*ids,const int*map,const half*lut,int pad){
 int v=blockIdx.x*NT+threadIdx.x;
 int row=v>>5;int e=ids[row];
 if(e<0||map[e]<0){
    if(pad)y[v]=make_uint4(0,0,0,0);
    return;
 }
 V20 a,b,o;
 a.u=x[row*64+(v&31)];b.u=x[row*64+(v&31)+32];
 #pragma unroll
 for(int i=0;i<8;i++){
   float z=__half2float(a.v[i]);
   float s=z/(1.f+expf(-z));
   if constexpr(T==3)o.v[i]=__hmul(lut[__half_as_ushort(a.v[i])],__hadd(b.v[i],__float2half(0.f)));
   if constexpr(T==0)o.v[i]=__float2half_rn(s*__half2float(b.v[i]));
   if constexpr(T==1)o.v[i]=__hmul(__float2half_rn(s),__hadd(b.v[i],__float2half(0.f)));
   if constexpr(T==2)o.v[i]=__hmul(__hdiv(a.v[i],__hadd(__float2half(1.f),hexp(__hneg(a.v[i])))),__hadd(b.v[i],__float2half(0.f)));
 }
 y[v]=o.u;
}
extern "C" int run(const uint4*x,uint4*y,const int*ids,const int*map,const half*lut,int pad,int mode,cudaStream_t st){
 #define OP(i,N,T) case i:silu20<N,T><<<36864*32/N,N,0,st>>>(x,y,ids,map,lut,pad);break;
 switch(mode){OP(0,32,0)OP(1,32,1)OP(2,32,2)OP(3,128,0)OP(4,128,1)OP(5,128,2)OP(6,32,3)OP(7,128,3)default:return -1;}
 return cudaPeekAtLastError();
}
