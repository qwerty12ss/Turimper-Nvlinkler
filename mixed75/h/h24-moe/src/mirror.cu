#include <cuda_runtime.h>
__global__ void mirror(const uint4* a,const uint4* b,uint4* c,uint4* peer,int remote){
 int t=blockIdx.x*128+threadIdx.x;
 constexpr int n=2304*256;
 #pragma unroll
 for(int j=0;j<2;j++){
    int i=t+(remote^j)*n;
    uint4 x=a[i],y=b[i],z;
    #define ADD(q) asm("add.rn.f16x2 %0,%1,%2;" : "=r"(z.q): "r"(x.q),"r"(y.q));
    ADD(x) ADD(y) ADD(z) ADD(w)
    #undef ADD
    if(!j)peer[t]=z;
    c[i]=z;
 }
}
extern "C" int sendadd(const uint4*a,const uint4*b,uint4*c,uint4*p,int r,cudaStream_t st) {
 mirror<<<4608,128,0,st>>>(a,b,c,p,r);return cudaPeekAtLastError();
}
