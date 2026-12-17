#include <cuda.h>
#include <cuda_runtime.h>
#include <optix_host.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <map>
#include <vector>
#include <random>
#include <fstream>
#include <iostream>
#include <chrono>
#include <string>
#include <cassert>
#include "shared.h"

using namespace std;
using H=unsigned short;
using U=unsigned;
using S=cudaStream_t;

#define C(x) do{auto err=cudaError_t(x);if(err!=cudaSuccess){cerr<<__LINE__<<" "<<#x<<" "<<cudaGetErrorString(err)<<endl;exit(2);}}while(0)
#define O(x) do{auto err=(x);if(err!=OPTIX_SUCCESS){cerr<<__LINE__<<" "<<#x<<" "<<int(err)<<" "<<optixGetErrorName(err)<<" "<<logstr<<endl;exit(3);}}while(0)
char logstr[8192]={};
template<class B> B* alloc(size_t n,const B*src=nullptr){
 B*b; C(cudaMalloc(&b,n*sizeof(B))); if(src)C(cudaMemcpy(b,src,n*sizeof(B),cudaMemcpyHostToDevice)); return b;
}
template<class B> vector<B> get(B*ptr,int n){
 vector<B> v(n); C(cudaMemcpy(v.data(),ptr,n*sizeof(B),cudaMemcpyDeviceToHost)); return v;
}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
struct RT {
 OptixDeviceContext ctx=nullptr;
 OptixPipeline pipe=nullptr;
 OptixShaderBindingTable sbt={};
 Rec saved;
 void init(){
   CUcontext cu; assert(cuCtxGetCurrent(&cu)==0&&cu);
   auto rc=optixInit(); if(rc){cerr<<"optixInit "<<rc<<endl;exit(4);}
   OptixDeviceContextOptions opt={};
   opt.logCallbackLevel=3;if(getenv("VALIDATE"))opt.validationMode=OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
   opt.logCallbackFunction=[](unsigned int level,const char*tag,const char*msg,void*){cerr<<level<<" "<<tag<<" "<<msg<<endl;};
   O(optixDeviceContextCreate(cu,&opt,&ctx));
   O(optixDeviceContextSetCacheEnabled(ctx,0));
   OptixPipelineCompileOptions pc={};
   pc.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
   pc.numPayloadValues=1; pc.numAttributeValues=2; pc.pipelineLaunchParamsVariableName=nullptr;
   pc.usesPrimitiveTypeFlags=static_cast<unsigned>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
   OptixModuleCompileOptions mc={}; OptixModule mod;
   ifstream f("build/rays.ptx");string ptx((istreambuf_iterator<char>(f)),{}); assert(ptx.size()>100);
   size_t len=sizeof(logstr); O(optixModuleCreate(ctx,&mc,&pc,ptx.c_str(),ptx.size(),logstr,&len,&mod));
   OptixProgramGroupDesc g[3]={}; OptixProgramGroup groups[3];
   g[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN; g[0].raygen.module=mod; g[0].raygen.entryFunctionName="__raygen__planes";
   g[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
   g[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
   OptixProgramGroupOptions go={}; len=sizeof(logstr); O(optixProgramGroupCreate(ctx,g,3,&go,logstr,&len,groups));
   OptixPipelineLinkOptions pl={}; pl.maxTraceDepth=1;
   len=sizeof(logstr);O(optixPipelineCreate(ctx,&pc,&pl,groups,3,logstr,&len,&pipe));
   O(optixPipelineSetStackSize(pipe,0,0,2048,1));
   Rec rec[3]; for(int i=0;i<3;i++)O(optixSbtRecordPackHeader(groups[i],&rec[i]));
   saved=rec[0];auto dr=alloc(3,rec); sbt.raygenRecord=(CUdeviceptr)dr;
   sbt.missRecordBase=(CUdeviceptr)(dr+1); sbt.missRecordCount=1; sbt.missRecordStrideInBytes=sizeof(Rec);
   sbt.hitgroupRecordBase=(CUdeviceptr)(dr+2); sbt.hitgroupRecordCount=1; sbt.hitgroupRecordStrideInBytes=sizeof(Rec);
 }
};
