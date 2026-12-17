#include <optix.h>
#include "filter.h"
extern "C" { __constant__ Params params; }
extern "C" __global__ void __raygen__filter(){
 unsigned i=optixGetLaunchIndex().x;
 float4 c=params.rows[i];
 optixTraverse(params.handle,make_float3(c.x,c.y,0.f),make_float3(0.f,0.f,1.f),0.f,c.z+params.guard,0.f,255,
      OPTIX_RAY_FLAG_DISABLE_ANYHIT|OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,0,1,0);
 params.out[i]=!optixHitObjectIsHit();
}
