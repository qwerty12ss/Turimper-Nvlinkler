#include <optix.h>
#include "shared.h"
extern "C" __global__ void __raygen__planes(){
 const Params &args=*reinterpret_cast<const Params*>(optixGetSbtDataPointer());
 const unsigned i=optixGetLaunchIndex().x, g=i/120,h=i%120;
 unsigned o=128*g+h;
 if(args.d>64||args.d<16||args.pairs>32||!args.a||!args.dst||!args.gas)return;
 float sum=0;
 #pragma unroll 1
 for(unsigned j=0;j<args.pairs;j++){
  const unsigned u=g*args.pairs+j;
  const float x=(int(u%192)-96)*6.f+args.a[h*args.d+2*j];
  const float y=(int(u/192)-96)*6.f+args.a[h*args.d+2*j+1];
  optixTraverse(args.gas,make_float3(x,y,0),make_float3(0,0,1),0.f,7.f,0.f,255,OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0);
  sum+=(optixHitObjectGetRayTmax()-4.f);
 }
 args.dst[o]=args.M*sum+(args.pairs==1?args.base[o]:0.f);
}
