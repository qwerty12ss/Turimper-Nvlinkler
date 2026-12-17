#include <optix.h>
#include "shared.h"
#ifndef USE_SBT
extern "C" { __constant__ Params params; }
#endif
extern "C" __global__ void __raygen__block(){
#ifdef USE_SBT
 const Params &params=*reinterpret_cast<const Params*>(optixGetSbtDataPointer());
#endif
 auto i=optixGetLaunchIndex().x;unsigned g=i/120,h=i%120;
 float4 a=params.planes[h];unsigned word=0;
 if(a.z<(params.crop?.75f:-1.5f)){word=~0u;}
 else if(a.z<=1.55f){
  optixTrace(params.handle,make_float3(a.x+(int(g)-16)*12.f,a.y,0.f),make_float3(0.f,0.f,1.f),
    0.f,2.f-a.z+0.00015f,0.f,255,OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,0,1,0,word);
 }
 params.votes[i]=word;
}
extern "C" __global__ void __anyhit__mask(){
 optixSetPayload_0(optixGetPayload_0()|(1u<<(optixGetPrimitiveIndex()&31)));
 optixIgnoreIntersection();
}
