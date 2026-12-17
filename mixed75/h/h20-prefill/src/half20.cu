#include <cuda_runtime.h>
__global__ void sumvec(const uint4 *a,const uint4 *b,uint4 *c){
 int tid=blockIdx.x*128+threadIdx.x;
 uint4 x=a[tid],y=b[tid],z;
 #define ADD(q) asm("add.rn.f16x2 %0,%1,%2;\n\tadd.rn.f16x2 %0,%0,%3;" : "=r"(z.q): "r"(x.q),"r"(y.q),"r"(0u));
 ADD(x) ADD(y) ADD(z) ADD(w)
 #undef ADD
 c[tid]=z;
}
extern "C" int sum2(const uint4*a,const uint4*b,uint4*c,cudaStream_t st) {
 sumvec<<<4608,128,0,st>>>(a,b,c);return cudaPeekAtLastError();
}
