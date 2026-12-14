// SM75 Qwen4 TP=2. The same 64-route plan is consumed by W13 and W2.
#include "mix13.cu"

// A row is a top-8 slot, not the token number. A token cannot select an expert twice.
template<bool NV,int S>
__device__ __forceinline__ void down(const U* __restrict__ W,const unsigned short* __restrict__ scale,
 const U* __restrict__ X,int grp,float (&c)[4][4]){
 int lane=threadIdx.x&31,g=lane>>2,pair=lane&3;
 uint4 bs;
 #pragma unroll 4
 for(int j=grp;j<16;j+=S){
   U x0=X[j*8+pair],x1=X[j*8+pair+4];
   if constexpr(NV){
     uint4 q=*reinterpret_cast<const uint4*>(W+j*4096+lane*4);
     U sc0=*reinterpret_cast<const U*>(scale+j*1024+g*4);
     U sc1=*reinterpret_cast<const U*>(scale+j*1024+g*4+2);
     U vals[4]={q.x,q.y,q.z,q.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U b=(i<2?sc0:sc1)>>(8*(i&1));
       U s0=twice((b&255)<<7),s1=twice(((b>>16)&255)<<7),z=vals[i];
       mma(c[i],de4(z<<12,s0),de4(z<<4,s1),x0);
       mma(c[i],de4(z<<8,s0),de4(z,s1),x1);
     }
   }else{
     auto q=reinterpret_cast<const uint4*>(W+j*8192+lane*8);
     uint4 a=q[0],b=q[1];
     if((j&7)==grp)bs=*reinterpret_cast<const uint4*>(scale+(j>>3)*2048+g*8);
     U scales[4]={bs.x,bs.y,bs.z,bs.w};
     U vals[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
     #pragma unroll
     for(int i=0;i<4;i++){
       U sc=mulh(scales[i],0x5c005c00u);
       U s0=twice(sc),s1=twice(sc>>16);
       U u=vals[2*i],v=vals[2*i+1];
       mma(c[i],de8(u<<8,s0),de8(v<<8,s1),x0);
       mma(c[i],de8(u,s0),de8(v,s1),x1);
     }
   }
 }
}

template<int WARP,int S>
__global__ void mix2(const Task* __restrict__ tasks,const int* count,
 const int* __restrict__ mapped,int off,const U* X,const U* W8,const unsigned short *s8,
 const U*W4,const unsigned short *s4,const float*g,const float*prob,half* y){
 constexpr int THREADS=32*WARP;
 constexpr int NT=32/WARP;
 int i=blockIdx.x/NT;
 if(i>=*count)return;
 const Task a=tasks[i];
 int t=threadIdx.x,part=t/THREADS,tid=t%THREADS,lane=t&31;
 int n64=blockIdx.x%NT*WARP+tid/32;
 int row=lane>>2;
 U mask=((row<4?a.lo:a.hi)>>(8*(row&3)))&255;
 int r=mask?row*8+__ffs(mask)-1:a.first;
 float c[4][4]={};
 int f=a.local4;
 if(f>=0){
    down<true,S>(W4+f*65536+n64*128,s4+f*16384+n64*32,X+r*128,part,c);
 }else{
    int e=mapped[a.first]+off;
    down<false,S>(W8+e*131072+n64*256,s8+e*4096+n64*64,X+r*128,part,c);
 }
 if constexpr(S>1){
   __shared__ float4 buf[S-1][4][THREADS];
   if(part){
    #pragma unroll
    for(int j=0;j<4;j++)buf[part-1][j][tid]=make_float4(c[j][0],c[j][1],c[j][2],c[j][3]);
   }
   __syncthreads();
   if(part)return;
   #pragma unroll
   for(int u=0;u<S-1;u++){
    #pragma unroll
    for(int j=0;j<4;j++){
     float4 b=buf[u][j][tid];
     c[j][0]+=b.x;c[j][1]+=b.y;c[j][2]+=b.z;c[j][3]+=b.w;
    }
   }
 }
 U bits=((lane&3)<2?a.lo:a.hi)>>(16*(lane&1));
 #pragma unroll
 for(int z=0;z<2;z++){
   U sel=(bits>>(z*8))&255;
   while(sel){
     int dst=((lane&3)*2+z)*8+__ffs(sel)-1;
     int out=dst*2048+n64*64+lane/4;
     float alpha=f>=0?g[f]*prob[dst]:1.f;
     #pragma unroll
     for(int j=0;j<4;j++){
       int p=out+j*16;
       y[p]=__float2half_rn(c[j][z]*alpha);
       y[p+8]=__float2half_rn(c[j][2+z]*alpha);
     }
     sel&=sel-1;
   }
 }
}

// Keep the two original rounding boundaries, including the final FP16 addition.
__global__ void sum8(const int*ids,const int*map,const float*prob,const half* y,half*out){
 int k=blockIdx.x*128+threadIdx.x,t=k>>11,h=k&2047;
 float a=0,b=0;
 #pragma unroll
 for(int j=0;j<8;j++){
   int r=t*8+j;
   unsigned id=ids[r];
   if(id<256){
    float z=__half2float(y[r*2048+h]);
    if(map[id]>=0)b+=z;else a=fmaf(z,prob[r],a);
   }
 }
 out[k]=__hadd(__float2half_rn(a),__float2half_rn(b));
}
extern "C" int w2(const Task* tasks,const int* count,const int* mapped,int off,const U* X,const U* W8,
 const unsigned short *s8,const U* W4,const unsigned short *s4,const float*g,const float*prob,
 half* y,int which,cudaStream_t stream){
 #define DOWN(w,s) mix2<w,s><<<(32/w)*64,32*w*s,0,stream>>>(tasks,count,mapped,off,X,W8,s8,W4,s4,g,prob,y)
 switch(which){
 case 11:DOWN(1,1);break;
 case 12:DOWN(1,2);break;
 case 21:DOWN(2,1);break;
 case 22:DOWN(2,2);break;
 case 41:DOWN(4,1);break;
 case 42:DOWN(4,2);break;
 default:return -1;
 }
 return cudaPeekAtLastError();
}
extern "C" int combine(const int*ids,const int*map,const float*prob,const half*y,half*out,cudaStream_t stream){
 sum8<<<128,128,0,stream>>>(ids,map,prob,y,out);
 return cudaPeekAtLastError();
}
