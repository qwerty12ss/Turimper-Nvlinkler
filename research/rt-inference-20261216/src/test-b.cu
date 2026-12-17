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
#include "split.h"
using namespace std;
using H=unsigned short;
using U=unsigned;
using S=cudaStream_t;
using T=lab13::Task;
#define C(x) do{auto err=cudaError_t(x);if(err!=cudaSuccess){cerr<<__LINE__<<" "<<#x<<" "<<cudaGetErrorString(err)<<endl;exit(2);}}while(0)
#define O(x) do{auto err=(x);if(err!=OPTIX_SUCCESS){cerr<<__LINE__<<" "<<#x<<" "<<int(err)<<" "<<optixGetErrorName(err)<<" "<<logstr<<endl;exit(3);}}while(0)
char logstr[8192]={};
template<class B> B* alloc(size_t n,const B*src=nullptr){
 B*b; C(cudaMalloc(&b,n*sizeof(B))); if(src)C(cudaMemcpy(b,src,n*sizeof(B),cudaMemcpyHostToDevice)); return b;
}
template<class B> vector<B> get(B*ptr,int n){
 vector<B> v(n); C(cudaMemcpy(v.data(),ptr,n*sizeof(B),cudaMemcpyDeviceToHost)); return v;
}
__global__ void truth(H*table){
 U i=blockDim.x*blockIdx.x+threadIdx.x;
 float x=__half2float(__ushort_as_half(i));
 table[i]=__half_as_ushort(__float2half_rn(x/(1.f+expf(-x))));
}
template<int M> __global__ void actcuda(const half* raw,half*act,const half *lut){
 int i=blockIdx.x*blockDim.x+threadIdx.x,row=i/(gridDim.x*2),col=i%(gridDim.x*2);
 int dst=(col&~15)+((col>>1)&3)*4+2*((col>>3)&1)+(col&1);
 act[row*256+dst]=lab13::exact_activation<M>(raw[row*512+col],raw[row*512+col+256],lut);
}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Rec { char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
struct RT {
 OptixDeviceContext ctx=nullptr;
 OptixPipeline pipe=nullptr;
 OptixShaderBindingTable sbt={};
 Params *par; Params host;
 H*lut;
 void launch(S s,int cols,Params *p=nullptr){
  O(optixLaunch(pipe,s,(CUdeviceptr)(p?p:par),sizeof(Params),&sbt,cols,p?256:64,1));
 }
 void init(S s,H*raw,H*act){
   CUcontext cu; assert(cuCtxGetCurrent(&cu)==0&&cu);
   auto rc=optixInit(); if(rc){cerr<<"optixInit "<<rc<<endl;exit(4);}
   OptixDeviceContextOptions opt={};
   opt.logCallbackLevel=3;
   opt.logCallbackFunction=[](unsigned int level,const char*tag,const char*msg,void*){cerr<<level<<" "<<tag<<" "<<msg<<endl;};
   O(optixDeviceContextCreate(cu,&opt,&ctx));
   O(optixDeviceContextSetCacheEnabled(ctx,0));
   OptixPipelineCompileOptions pc={};
   pc.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
   pc.numPayloadValues=1; pc.numAttributeValues=2; pc.pipelineLaunchParamsVariableName="params";
   pc.usesPrimitiveTypeFlags=static_cast<unsigned>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
   OptixModuleCompileOptions mc={}; OptixModule mod;
   ifstream f("build/rays.ptx");string ptx((istreambuf_iterator<char>(f)),{}); assert(ptx.size()>100);
   size_t len=sizeof(logstr); O(optixModuleCreate(ctx,&mc,&pc,ptx.c_str(),ptx.size(),logstr,&len,&mod));
   OptixProgramGroupDesc g[3]={}; OptixProgramGroup groups[3];
   g[0].kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN; g[0].raygen.module=mod; g[0].raygen.entryFunctionName="__raygen__silu";
   g[1].kind=OPTIX_PROGRAM_GROUP_KIND_MISS;
   g[2].kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
   OptixProgramGroupOptions go={}; len=sizeof(logstr); O(optixProgramGroupCreate(ctx,g,3,&go,logstr,&len,groups));
   OptixPipelineLinkOptions pl={}; pl.maxTraceDepth=1;
   len=sizeof(logstr);O(optixPipelineCreate(ctx,&pc,&pl,groups,3,logstr,&len,&pipe));
   O(optixPipelineSetStackSize(pipe,0,0,2048,1));
   Rec rec[3]; for(int i=0;i<3;i++)O(optixSbtRecordPackHeader(groups[i],&rec[i]));
   auto dr=alloc(3,rec); sbt.raygenRecord=(CUdeviceptr)dr;
   sbt.missRecordBase=(CUdeviceptr)(dr+1); sbt.missRecordCount=1; sbt.missRecordStrideInBytes=sizeof(Rec);
   sbt.hitgroupRecordBase=(CUdeviceptr)(dr+2); sbt.hitgroupRecordCount=1; sbt.hitgroupRecordStrideInBytes=sizeof(Rec);
   lut=alloc<H>(65536); truth<<<256,256,0,s>>>(lut); C(cudaStreamSynchronize(s));
   auto h=get(lut,65536); vector<float3> v;
   for(int y=0;y<256;y++)for(int x=0;x<256;){
     auto z=[&](int a){return int(h[y*256+a]);};
     int m=x<255?z(x+1)-z(x):0;
     int end=x;while(end<255&&z(end+1)-z(end)==m)end++;
     float mid=(end+x)*.5f,w=end-x+1;
     auto add=[&](float a,float b){v.push_back(make_float3(a,b, (1.f+z(x)+(a-x)*m)/1024.f));};
     add(mid-w,y-.5f);add(mid+w,y-.5f);add(mid,y+.5f); x=end+1;
   }
   CUdeviceptr verts=(CUdeviceptr)alloc(v.size(),v.data()); U flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
   OptixBuildInput bi={};bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;auto& tri=bi.triangleArray;
   tri.vertexBuffers=&verts;tri.numVertices=v.size();tri.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
   tri.flags=&flags;tri.numSbtRecords=1;
   OptixAccelBuildOptions bo={};bo.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
   bo.operation=OPTIX_BUILD_OPERATION_BUILD;OptixAccelBufferSizes sizes;
   O(optixAccelComputeMemoryUsage(ctx,&bo,&bi,1,&sizes));
   auto temp=(CUdeviceptr)alloc<char>(sizes.tempSizeInBytes),gas=(CUdeviceptr)alloc<char>(sizes.outputSizeInBytes);
   OptixTraversableHandle handle;
   O(optixAccelBuild(ctx,s,&bo,&bi,1,temp,sizes.tempSizeInBytes,gas,sizes.outputSizeInBytes,&handle,nullptr,0));
   C(cudaStreamSynchronize(s));
   Params p={handle,raw,act,0};host=p;par=alloc(1,&p);
   auto check=alloc<unsigned>(65536);p.out=(H*)check;p.test=1;auto test=alloc(1,&p);
   int mismatch=0,finite=0,miss=0;
   for(int run=0;run<3;run++){
    C(cudaMemsetAsync(check,255,262144,s));launch(s,256,test);C(cudaStreamSynchronize(s));
    auto res=get(check,65536);
    for(int i=0;i<65536;i++)if(res[i]!=h[i]){
      if(++mismatch<=6)cerr<<"diff "<<i<<" "<<h[i]<<" "<<res[i]<<endl;
      finite+=((i&0x7c00)!=0x7c00);miss+=res[i]>65535;
    }
   }
   cout<<"triangles "<<v.size()/3<<" GAS allocated "<<sizes.outputSizeInBytes<<" temp "<<sizes.tempSizeInBytes
       <<" code checks 196608 bitdiff "<<mismatch<<" finite "<<finite<<" miss "<<miss<<endl;
   assert(!mismatch);
 }
};
using Pair=int(*)(const void*,const void*,const void*,int,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,const void*,int,S);
__global__ void actrows(const half* raw,half* act,const int*rows){
 int col=threadIdx.x, row=rows[blockIdx.x];
 int dst=(col&~15)+((col>>1)&3)*4+2*((col>>3)&1)+(col&1);
 act[row*256+dst]=lab13::exact_activation<0>(raw[row*512+col],raw[row*512+col+256],nullptr);
}
struct Trial{
 string root="../qwen4-35b-sm75-tp2-20261204/performance/";
 Pair base13,base2;
 S a,b; cudaEvent_t ready,done,t0,t1;
 RT rt;
 T*tasks=alloc<T>(64);
 int*cnt=alloc<int>(6);
 H*act=alloc<H>(16384),*sum=alloc<H>(16384),*raw=alloc<H>(32768);
 void*p[16]={};
 void init(){
  void* lib=dlopen((root+"tp2-H12-round6-engine-1216/h12_pairmix.so").c_str(),RTLD_NOW|RTLD_LOCAL);
  if(!lib){cerr<<dlerror()<<endl;exit(5);}
  base13=(Pair)dlsym(lib,"paired13");base2=(Pair)dlsym(lib,"paired2");assert(base13&&base2);
  C(cudaStreamCreateWithFlags(&a,cudaStreamNonBlocking));C(cudaStreamCreateWithFlags(&b,cudaStreamNonBlocking));
  C(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));C(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
  C(cudaEventCreate(&t0)); C(cudaEventCreate(&t1));rt.init(a,raw,act);
 }
 struct Split {
  T* order=alloc<T>(64);
  int* rows=alloc<int>(64);
  Params* param=alloc<Params>(1);
  int early=0,late=0,nrow=0;
 };
 map<string,Split> plans;
 cudaGraphExec_t ctrl=nullptr;
 void load(string tag){
  string dir=root+"tp2-ncu-5-1214/control/sample-"+tag+"/";
  int off=999;ifstream(dir+"offset")>>off;assert(off==0);
  int sizes[]={256,256,1024,256,32768,32768,268435456,4194304,134217728,2097152,42467328,5308416,324,21233664,2654208,324};
  vector<char> buf(8<<20);
  for(int i=0;i<16;i++){
   if(!p[i])C(cudaMalloc(&p[i],sizes[i]));
   ifstream f(dir+to_string(i),ios::binary|ios::ate);assert(f.tellg()==sizes[i]); f.seekg(0);
   for(int j=0;j<sizes[i];j+=buf.size()){
     int n=min<int>(buf.size(),sizes[i]-j);f.read(buf.data(),n);assert(f);
     C(cudaMemcpy((char*)p[i]+j,buf.data(),n,cudaMemcpyHostToDevice));
   }
  }
  auto ids=get((int*)p[0],64),fmt=get((int*)p[2],256),mapping=get((int*)p[3],64);
  map<int,uint64_t> masks;for(int i=0;i<64;i++){assert(ids[i]>=0&&ids[i]<256);masks[ids[i]]|=1ull<<i;}
  vector<T> ts(64);int n=0;uint64_t four=0;
  for(auto [id,bits]:masks){
   int first=__builtin_ctzll(bits);
   for(int j=first;j<64;j++)if((bits>>j)&1)assert(mapping[j]==mapping[first]);
   ts[n++]={first,fmt[id],U(bits),U(bits>>32)};
   if(fmt[id]>=0)four|=bits;
  }
  U control[]={U(n),0,~0u,U(four),~0u,U(four>>32)};
  for(string label:{"N1","N4","NA","F1","F4","FA"}){
    auto &u=plans[label];auto copy=ts;
    bool nv=label[0]=='N';stable_partition(copy.begin(),copy.begin()+n,[&](T t){return (t.local4>=0)==nv;});
    int small=count_if(copy.begin(),copy.begin()+n,[](T t){return t.local4>=0;});
    u.early=(label[1]=='A'?small:label[1]-'0');u.late=n-u.early;vector<int> rows;
    for(int j=0;j<u.early;j++){
      assert((copy[j].local4>=0)==nv);
      uint64_t bits=copy[j].lo+(uint64_t(copy[j].hi)<<32);
      for(int k=0;k<64;k++)if((bits>>k)&1)rows.push_back(k);
    }
    sort(rows.begin(),rows.end());u.nrow=rows.size();
    auto pr=rt.host;pr.rows=u.rows;
    C(cudaMemcpy(u.order,copy.data(),64*sizeof(T),cudaMemcpyHostToDevice));
    C(cudaMemcpy(u.rows,rows.data(),u.nrow*sizeof(int),cudaMemcpyHostToDevice));
    C(cudaMemcpy(u.param,&pr,sizeof(pr),cudaMemcpyHostToDevice));
  }
  C(cudaMemcpy(tasks,ts.data(),64*sizeof(T),cudaMemcpyHostToDevice));
  C(cudaMemcpy(cnt,control,sizeof(control),cudaMemcpyHostToDevice));
  C(cudaDeviceSynchronize());
  cout<<"capture "<<tag<<" unique "<<n<<" NVFP4 routes "<<__builtin_popcountll(four)<<endl;
 }
 void w13(bool trace=false){C(base13(tasks,cnt,p[3],0,p[4],p[6],p[7],p[10],p[11],p[12],act,trace?raw:nullptr,nullptr,110001,a));}
 void w2(){C(base2(tasks,cnt,p[3],0,act,p[8],p[9],p[13],p[14],p[15],p[1],sum,nullptr,111182,a));}
 template<int M>void part(int start,int tiles,S stream=nullptr,T* list=nullptr,int groups=64){
   lab13::merge13<M,0,0,1><<<dim3(tiles,groups),256,0,stream?stream:a>>>(list?list:tasks,cnt,(int*)p[3],0,(U*)p[4],(U*)p[6],(H*)p[7],(U*)p[10],(H*)p[11],(float*)p[12],(half*)act,(half*)raw,(half*)rt.lut,start);
   C(cudaPeekAtLastError());
 }
 void activate(char type,int n,S st){
  if(type=='R')rt.launch(st,n*64);
  if(type=='L')actcuda<1><<<n*32,128,0,st>>>((half*)raw,(half*)act,(half*)rt.lut);
  if(type=='C')actcuda<0><<<n*32,128,0,st>>>((half*)raw,(half*)act,(half*)rt.lut);
  C(cudaPeekAtLastError());
 }
 void fork(){C(cudaEventRecord(ready,a));C(cudaStreamWaitEvent(b,ready));}
 void join(){C(cudaEventRecord(done,b));C(cudaStreamWaitEvent(a,done));}
 void run(string name){
   if(name=="graph"){C(cudaGraphLaunch(ctrl,a));return;}
   if(name=="ordered"){part<0>(0,4,a,plans["NA"].order);w2();return;}
   if(name=="reverse"){part<0>(0,4,a,plans["FA"].order);w2();return;}
   if(name[0]=='N'||name[0]=='F'){
     auto &u=plans.at(name.substr(0,2));char kind=name[2];
     fork();
     if(kind=='S')part<0>(0,4,b,u.order,u.early);
     else part<3>(0,4,b,u.order,u.early);
     part<0>(0,4,a,u.order+u.early,u.late);
     if(kind=='R'){O(optixLaunch(rt.pipe,b,(CUdeviceptr)u.param,sizeof(Params),&rt.sbt,256,u.nrow,1));}
     if(kind=='C'){actrows<<<u.nrow,256,0,b>>>((half*)raw,(half*)act,u.rows);C(cudaPeekAtLastError());}
     join();w2();return;
   }
   if(name.size()==3&&name[2]=='d'){
     int n=name[1]-'0';fork();
     if(name[0]=='S')part<0>(0,n,b);else part<3>(0,n,b);
     part<0>(n,4-n);
     activate(name[0],n,b);join();w2();return;
   }
   if(name=="fused"){w13();w2();return;}
   if(name=="w13"){w13();return;}
   if(name=="local13"){part<0>(0,4);return;}
   if(name=="gate13"){part<4>(0,4);return;}
   if(name=="raw13"){part<3>(0,4);return;}
   if(name.substr(0,3)=="act"){activate(name[3],4,a);return;}
   int n=name[1]-'0';
   part<3>(0,n);
   bool overlap=name[2]=='p';
   if(overlap)fork();
   activate(name[0],n,overlap?b:a);
   if(n<4)part<0>(n,4-n);
   if(overlap)join();
   w2();
 }
};
using Graph=map<string,cudaGraphExec_t>;
static int diffs(const vector<H>&a,const vector<H>&b){int d=0;assert(a.size()==b.size());for(int i=0;i<int(a.size());i++)d+=a[i]!=b[i];return d;}
int main(int argc,char**argv){
 assert(argc==2);string out=argv[1];
 int devs;C(cudaGetDeviceCount(&devs));assert(devs==1);cudaDeviceProp prop;C(cudaGetDeviceProperties(&prop,0));
 assert(prop.pciBusID==5&&prop.pciDeviceID==0&&prop.major==7&&prop.minor==5&&prop.multiProcessorCount==68);
 cout<<"device "<<prop.name<<" PCI "<<prop.pciBusID<<" SM "<<prop.multiProcessorCount<<endl;
 C(cudaSetDevice(0));
 Trial t;t.init();
 vector<string> names={"fused","ordered","reverse","graph","R1p","R1s","actR","actC","actL","R4s"};
 for(string label:{"N1","N4","NA","F1","F4","FA","1","2"})for(char op:string("RCS")){
   if(label.size()==1)names.push_back(string(1,op)+label+"d");
   else names.push_back(label+op);
 }
 constexpr int inner=8;
 auto replay=[&](const string& key){for(int j=0;j<inner;j++)t.run(key);};
 ofstream csv(out+".csv"),audit(out+"-bits.csv");
 csv<<"capture,round,name,us\n";audit<<"capture,repeat,name,act_diff,sum_diff\n";
 mt19937 rng(7580);
 for(string tag:{"jsonedit-0","jsonedit-1","diffedit-0","diffedit-1","last-0","last-1"}){
   t.load(tag);
   t.w13(true);t.w2();C(cudaStreamSynchronize(t.a));
   auto truthRaw=get(t.raw,32768),truthAct=get(t.act,16384),truthSum=get(t.sum,16384);
   for(auto *ref:{&truthRaw,&truthAct,&truthSum})for(auto v:*ref)assert((v&0x7c00)!=0x7c00);
   if(!t.ctrl){
    cudaGraph_t g;C(cudaStreamBeginCapture(t.a,cudaStreamCaptureModeThreadLocal));t.run("fused");
    C(cudaStreamEndCapture(t.a,&g));C(cudaGraphInstantiate(&t.ctrl,g,0));C(cudaGraphDestroy(g));
   }
   for(auto key:names)t.run(key);C(cudaStreamSynchronize(t.a));
   for(int rep=0;rep<3;rep++)for(auto key:names){
     if(key=="gate13"||key=="raw13")continue;
     bool only=key.substr(0,3)=="act";
     bool sum=(!only&&key!="w13"&&key!="local13");
     C(cudaMemsetAsync(t.act,255,32768,t.a));C(cudaMemsetAsync(t.sum,255,32768,t.a));
     if(only)C(cudaMemcpyAsync(t.raw,truthRaw.data(),65536,cudaMemcpyHostToDevice,t.a));
     else C(cudaMemsetAsync(t.raw,255,65536,t.a));
     if(rep==0)t.run(key);else replay(key);
     C(cudaStreamSynchronize(t.a));int da=diffs(truthAct,get(t.act,16384)),ds=sum?diffs(truthSum,get(t.sum,16384)):-1;
     audit<<tag<<","<<rep<<","<<key<<","<<da<<","<<ds<<endl;
     if(da||ds>0){cerr<<"bit mismatch "<<key<<" "<<da<<" "<<ds<<endl;exit(7);}
   }
   C(cudaMemcpyAsync(t.raw,truthRaw.data(),65536,cudaMemcpyHostToDevice,t.a));
   for(int rep=-4;rep<31;rep++){
    shuffle(names.begin(),names.end(),rng);
    for(auto key:names){
     C(cudaEventRecord(t.t0,t.a));
     replay(key);
     replay(key);
     C(cudaEventRecord(t.t1,t.a)); C(cudaEventSynchronize(t.t1));float ms;
     C(cudaEventElapsedTime(&ms,t.t0,t.t1));
     if(rep>=0)csv<<tag<<","<<rep<<","<<key<<","<<ms*1000/(2*inner)<<"\n";
    }
   }
   csv.flush();
 }
 cout<<"success"<<endl;
}
