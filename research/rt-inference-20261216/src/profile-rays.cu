#include <optix.h>
#include <cuda_fp16.h>
#include "shared.h"
extern "C" { __constant__ Params params; }
extern "C" __global__ void __raygen__silu(){
  uint3 i=optixGetLaunchIndex();
  unsigned col=i.x,row=params.rows?params.rows[i.y]:i.y;
  unsigned v=params.test?(row*256+col):params.raw[row*512+col];
  unsigned code;
  if(params.lut)code=params.lut[v];else{
  optixTraverse(params.gas,make_float3(float(v&255),float(v>>8),0.f),make_float3(0.f,0.f,1.f),
                0.f,100.f,0.f,255,OPTIX_RAY_FLAG_DISABLE_ANYHIT,0,1,0);
  code=__float2uint_rn(1024.f*optixHitObjectGetRayTmax())-1u;
  }
  if(params.test){ ((unsigned*)params.out)[v]=code; return; }
  float up=__fadd_rn(__half2float(__ushort_as_half(params.raw[row*512+col+256])),0.f);
  unsigned dst=(col&~15)+((col>>1)&3)*4+2*((col>>3)&1)+(col&1);
  params.out[row*256+dst]=__half_as_ushort(__float2half_rn(__half2float(__ushort_as_half(code))*up));
}
