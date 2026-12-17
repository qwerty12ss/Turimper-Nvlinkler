#include "fcommon.h"
__global__ void direct(const float4 *rows,const float4* p,int* out,int n,float guard){
 int row=(blockIdx.x*128+threadIdx.x)>>5,lane=threadIdx.x&31;
 if(row>=n)return;
 float4 a=rows[row];bool keep=false;
 #pragma unroll
 for(int i=0;i<4;i++){
  int j=lane+i*32;
  if(j<120){
    float4 b=p[j];
    keep|=(fmaf(a.x,b.x,fmaf(a.y,b.y,b.z))<=a.z+guard);
  }
 }
 bool miss=!__any_sync(0xffffffff,keep);
 if(!lane)out[row]=miss;
}
int main(int argc,char**argv){
 assert(argc==2);string out=argv[1];
 int devs;C(cudaGetDeviceCount(&devs));assert(devs==1);cudaDeviceProp prop;C(cudaGetDeviceProperties(&prop,0));
 assert(prop.pciBusID==5&&prop.pciDeviceID==0&&prop.major==7&&prop.minor==5&&prop.multiProcessorCount==68);
 cout<<"device "<<prop.name<<" PCI "<<prop.pciBusID<<" SM "<<prop.multiProcessorCount<<endl;
 C(cudaSetDevice(0));S s;C(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));RT rt;rt.init();
 cudaEvent_t a,b;C(cudaEventCreate(&a));C(cudaEventCreate(&b));
 ofstream csv(out+".csv"),acc(out+"-bits.csv");
 csv<<"case,block,name,round,us\n";acc<<"case,block,name,guard,rep,n,skip,disagree,extra_skips,lost_winners_blocks\n";
 mt19937 rng(732);
 for(string label:{"random","cluster"})for(int block:{64,16}){
  int n=65664/block;
  vector<float4> p(120),rows(n);vector<int2> refs(n);
  ifstream f("build/"+label+to_string(block)+".dat",ios::binary);
  f.read((char*)p.data(),120*16);f.read((char*)rows.data(),n*16);f.read((char*)refs.data(),n*8);assert(f&&f.peek()==EOF);
  auto pp=alloc(120,p.data()),rr=alloc(n,rows.data());auto dst=alloc<int>(n);
  vector<float3> v;
  for(auto q:p){auto vertex=[&](float x,float y){v.push_back(make_float3(x,y,x*q.x+y*q.y+q.z));};
    vertex(-2,-2);vertex(6,-2);vertex(-2,6);}
  CUdeviceptr verts=(CUdeviceptr)alloc(v.size(),v.data());U flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  OptixBuildInput bi={};bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;auto& tri=bi.triangleArray;
  tri.vertexBuffers=&verts;tri.numVertices=v.size();tri.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
  tri.flags=&flags;tri.numSbtRecords=1;
  OptixAccelBuildOptions bo={};bo.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_BUILD|OPTIX_BUILD_FLAG_ALLOW_UPDATE;
  bo.operation=OPTIX_BUILD_OPERATION_BUILD;OptixAccelBufferSizes sizes;
  O(optixAccelComputeMemoryUsage(rt.ctx,&bo,&bi,1,&sizes));
  auto nb=max(sizes.tempSizeInBytes,sizes.tempUpdateSizeInBytes);
  auto temp=(CUdeviceptr)alloc<char>(nb),gas=(CUdeviceptr)alloc<char>(sizes.outputSizeInBytes);
  OptixTraversableHandle handle;
  auto update=[&](){O(optixAccelBuild(rt.ctx,s,&bo,&bi,1,temp,nb,gas,sizes.outputSizeInBytes,&handle,nullptr,0));};
  update();C(cudaStreamSynchronize(s));bo.operation=OPTIX_BUILD_OPERATION_UPDATE;
  cout<<label<<" block "<<block<<" rays "<<n<<" bytes "<<sizes.outputSizeInBytes<<" update scratch "<<sizes.tempUpdateSizeInBytes<<endl;
  Params h={handle,rr,dst,0};Params* par=alloc(1,&h);
  auto run=[&](string key){
    if(key=="CUDA"){direct<<<(n+3)/4,128,0,s>>>(rr,pp,dst,n,h.guard);C(cudaPeekAtLastError());return;}
    if(key!="static"){update();assert(handle==h.handle);}
    if(key!="update"){O(optixLaunch(rt.pipe,s,(CUdeviceptr)par,sizeof(Params),&rt.sbt,n,1,1));}
  };
  for(int guard:{0,1}){
    h.guard=guard*0.0000152587890625f;C(cudaMemcpyAsync(par,&h,sizeof(h),cudaMemcpyHostToDevice,s));
    for(int rep=0;rep<3;rep++)for(string key:{"CUDA","static","dynamic"}){
     C(cudaMemsetAsync(dst,0xff,n*4,s));run(key);C(cudaStreamSynchronize(s));auto got=get(dst,n);
     int skip=0,diff=0,extra=0,bad=0;
     for(int i=0;i<n;i++){assert(got[i]==0||got[i]==1);skip+=got[i];diff+=got[i]!=refs[i].x;extra+=got[i]&&!refs[i].x;bad+=got[i]&&!refs[i].y;}
     acc<<label<<","<<block<<","<<key<<","<<guard<<","<<rep<<","<<n<<","<<skip<<","<<diff<<","<<extra<<","<<bad<<endl;
    }
  }
  vector<string> names={"CUDA","static","dynamic","update"};
  for(int rep=-5;rep<41;rep++){
   shuffle(names.begin(),names.end(),rng);
   for(auto key:names){
    C(cudaEventRecord(a,s));for(int j=0;j<32;j++)run(key);C(cudaEventRecord(b,s));C(cudaEventSynchronize(b));float ms;
    C(cudaEventElapsedTime(&ms,a,b));if(rep>=0)csv<<label<<","<<block<<","<<key<<","<<rep<<","<<ms*1000/32<<endl;
   }
  }
 }
 cout<<"success"<<endl;
}
