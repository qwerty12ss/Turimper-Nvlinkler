// Read both 8x10240 activations after a standard vLLM custom_all_gather.
// No peer allocation, registration, handwritten inter-GPU waits or atomics.
#include "../lane14/lane14.cu"
template<int CTA>
__global__ void compare17(const uint4* x,int* flags){
   int i=blockIdx.x*CTA+threadIdx.x;
   constexpr int N=8*10240/8;
   U any=0;
   #pragma unroll
   for(;i<N;i+=32*CTA){
      uint4 a=x[i],b=x[i+N];
      any|=(a.x^b.x)|(a.y^b.y)|(a.z^b.z)|(a.w^b.w);
   }
   int bit=__syncthreads_or(any!=0);
   if(!threadIdx.x)flags[blockIdx.x]=bit;
}
template<bool STAGED>
__global__ void finish17(const U *X,const U *Wother,const uint2* both,const int* flags,H* Y,int rank){
   const int lane=threadIdx.x, m=blockIdx.x;
   const bool different=__any_sync(0xffffffffu,flags[lane]!=0);
   if(!different){
      if constexpr(!STAGED){
          int j=m*32+lane; // 4096 uint2 chunks, 512 per output row.
          int input=((j>>8)&1)*2048+(j>>9)*256+(j&255);
          reinterpret_cast<uint2*>(Y)[j]=both[input];
      }
      return;
   }
   if constexpr(!STAGED){
       // The neighbor's output is for another activation. Keep only the
       // half computed locally and reconstruct the rest using local weights.
       if(m<64){
           int j=m*32+lane;
           int dst=(j>>8)*512+rank*256+(j&255);
           reinterpret_cast<uint2*>(Y)[dst]=both[rank*2048+j];
       }
   }
   int u=lane&3,g=lane>>2;
   F4 r={0,0,0,0};
   constexpr int k=10240;
   #pragma unroll 1
   for(int t=0;t<80;t+=2){
       U b[2][16],x[2][16];
       #pragma unroll
       for(int p=0;p<2;p++){
          int wi=at(m>>1,t+p,k,lane)+(m&1)*416;
          packet<false>(Wother,wi,lane,b[p]);
          #pragma unroll
          for(int j=0;j<16;j++)x[p][j]=X[(g*k+(t+p)*128)/2+4*j+u];
       }
       #pragma unroll
       for(int p=0;p<2;p++){
          #pragma unroll
          for(int j=0;j<16;j++)mma(r,x[p][j],0u,b[p][j]);
       }
   }
   *reinterpret_cast<__half2*>(Y+g*2048+(1-rank)*1024+m*8+2*u)
       =__floats2half2_rn(r.a*.125f,r.b*.125f);
}
extern "C" int check17(const uint4* x,int* flags,int mode,cudaStream_t stream){
   if(mode==0)compare17<128><<<32,128,0,stream>>>(x,flags);
   else compare17<320><<<32,320,0,stream>>>(x,flags);
   return cudaPeekAtLastError();
}
extern "C" int merge17(const U* x,const U* wo,const uint2* both,const int* flags,H* y,
                       int rank,int staged,cudaStream_t stream){
    if(staged)finish17<true><<<128,32,0,stream>>>(x,wo,both,flags,y,rank);
    else finish17<false><<<128,32,0,stream>>>(x,wo,both,flags,y,rank);
    return cudaPeekAtLastError();
}
