#include "static15/static15.cu"
__global__ void order19(const U* __restrict__ x,U* __restrict__ z){
 int l=threadIdx.x&31,t=blockIdx.x/4,i=blockIdx.x%4;
 int start=(l>>2)*1024+t*64+16*i+(l&3);
 *reinterpret_cast<uint4*>(z+t*512+i*128+l*4)=make_uint4(x[start],x[start+4],x[start+8],x[start+12]);
}
template<bool Wide,bool PX,int R,bool CG,int Fast>
__global__ void dense19(const U* __restrict__ X,const U* __restrict__ W,const T* __restrict__ M,
          const U* __restrict__ side,const U* __restrict__ active,H* __restrict__ Y,int n){
    int l=threadIdx.x,g=l>>2,u=l&3;
    int m=blockIdx.x, tile=Wide?m:m/2,part=Wide?0:m&1;
    U flags=active[tile];
    F4 f={};
    #pragma unroll R
    for(int k=0;k<16;k++){
      int b=tile*16+k;
      const U* w=W+b*768+l*4+part*384;
      const T* map=M+b*16+g+part*8;
      U a[16],p[12],q[12],r[16],x[16];
      U ma=0,mb=0;
      if constexpr(Fast==1){
         ma=map[0];if constexpr(Wide)mb=map[8];
      }
      getpacket15<CG>(w,p);
      if constexpr(Wide)getpacket15<CG>(w+384,q);
      if constexpr(PX){
        #pragma unroll
        for(int j=0;j<4;j++){
          uint4 v=reinterpret_cast<const uint4*>(X)[(k*4+j)*32+l];
          x[4*j]=v.x;x[4*j+1]=v.y;x[4*j+2]=v.z;x[4*j+3]=v.w;
        }
      }else{
        #pragma unroll
        for(int j=0;j<16;j++)x[j]=X[g*1024+k*64+4*j+u];
      }
      bool slow;
      if constexpr(Fast==1)slow=__any_sync(0xffffffff,ma|mb);
      else if constexpr(Wide)slow=flags&(65537u<<k);
      else slow=flags&(1u<<(16*part+k));
      if(slow){
          if constexpr(Fast==0){ma=map[0];if constexpr(Wide)mb=map[8];}
          restore15<true>(a,p,ma,side,u);
          if constexpr(Wide)restore15<true>(r,q,mb,side,u);
      }else{
          decode(a,p);
          if constexpr(Wide)decode(r,q);
      }
      #pragma unroll
      for(int j=0;j<16;j++){
        if constexpr(Wide)mma(f,a[j],r[j],x[j]);
        else mma(f,x[j],0,a[j]);
      }
    }
    if constexpr(Wide){
      int c=tile*16+g;
      Y[2*u*n+c]=__float2half_rn(f.a*.125f);
      Y[(2*u+1)*n+c]=__float2half_rn(f.b*.125f);
      Y[2*u*n+c+8]=__float2half_rn(f.c*.125f);
      Y[(2*u+1)*n+c+8]=__float2half_rn(f.d*.125f);
    }else *reinterpret_cast<half2*>(Y+g*n+8*m+2*u)=__floats2half2_rn(f.a*.125f,f.b*.125f);
}
extern "C" int d19(int id,const U* X,U* Z,const U* W,const T*M,const U* S,const U* A,H*Y,int n,cudaStream_t st){
 if(id&32)order19<<<64,32,0,st>>>(X,Z);
 switch(id&31){
#define CASE(i,w,p,r,c,m) case i:dense19<w,p,r,c,m><<<n/(w?16:8),32,0,st>>>(p?Z:X,W,M,S,A,Y,n);break
#define GROUP(i,w,p) CASE(i,w,p,1,0,0);CASE(i+1,w,p,1,1,0);CASE(i+2,w,p,2,1,0);CASE(i+3,w,p,2,0,0);CASE(i+4,w,p,1,1,1);CASE(i+5,w,p,1,0,1)
 GROUP(0,1,0);GROUP(8,0,0);GROUP(16,1,1);GROUP(24,0,1);
 default:return -1;
 }
 return cudaPeekAtLastError();
}
