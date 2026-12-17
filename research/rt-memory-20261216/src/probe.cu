#include "rt.h"
#include "score.h"
#include "tensor_mask.cuh"
using Fn=int(*)(const half*,const half*,const int*,const int*,float*,const half*,const int*,const int*,int,int,int,int,int,int,int,int,S);
Fn ref19;
#include <numeric>
#include <cstring>
// The lower and upper margins are empirical. The original WMMA result is the reference.
constexpr float guard=0.002f;
__global__ void forms(const half* q,const float4* meta,const int *seeds,float4 *tmp,float *low){
 int s=blockIdx.x, row=s/15, mask=s%15+1,l=threadIdx.x;
 float rem=0,px=0,py=0;
 #pragma unroll
 for(int i=0;i<4;i++){
  int j=i*32+l;float f=0;
  #pragma unroll
  for(int h=0;h<4;h++)if(mask&(1<<h))f+=__half2float(q[row*512+h*128+j]);
  if(!i){px=__shfl_sync(0xffffffff,f,0);py=__shfl_sync(0xffffffff,f,1);}
  if(j>=2)rem=fmaf(f,f,rem);
 }
 for(int d=16;d;d>>=1)rem+=__shfl_xor_sync(0xffffffff,rem,d);
 rem=sqrtf(rem);float norm=sqrtf(px*px+py*py);
 int bin=int((atan2f(py,px)+3.141592654f)*(256.f/6.283185307f))&255;
 float val=1e20f;
 if(l<8){
   float4 b=meta[seeds[8*bin+l]];
   val=b.x*px+b.y*py-b.z*norm-b.w*rem-guard;
 }
 for(int d=4;d;d>>=1)val=fminf(val,__shfl_xor_sync(0xffffffff,val,d));
 if(!l){tmp[s]=make_float4(px,py,norm,rem);atomicMax((int*)&low[row],__float_as_int(fmaxf(0.f,val)));}
}
__global__ void shortform(const half* q,const float4* meta,const int *seeds,float4 *p,float *low,float tail){
 int row=blockIdx.x, w=threadIdx.x/32, s=row*15+w, mask=w+1, l=threadIdx.x%32;
 float rem=0,px=0,py=0;
 #pragma unroll
 for(int i=0;i<4;i++){
  int j=i*32+l;float f=0;
  #pragma unroll
  for(int h=0;h<4;h++)if(mask&(1<<h))f+=__half2float(q[row*512+h*128+j]);
  if(!i){px=__shfl_sync(0xffffffff,f,0);py=__shfl_sync(0xffffffff,f,1);}
  if(j>=2)rem=fmaf(f,f,rem);
 }
 for(int d=16;d;d>>=1)rem+=__shfl_xor_sync(0xffffffff,rem,d);
 rem=sqrtf(rem);float norm=sqrtf(px*px+py*py);
 int bin=int((atan2f(py,px)+3.141592654f)*(256.f/6.283185307f))&255;
 float val=1e20f;
 if(l<8){
   float4 b=meta[seeds[8*bin+l]];
   val=b.x*px+b.y*py-b.z*norm-b.w*rem-guard;
 }
 for(int d=4;d;d>>=1)val=fminf(val,__shfl_xor_sync(0xffffffff,val,d));

 __shared__ float vals[16];
 if(!l)vals[w]=val;
 __syncthreads();
 float limit=0.f;
 #pragma unroll
 for(int j=0;j<15;j++)limit=fmaxf(limit,vals[j]);
 if(!l){
  if(w==0)low[row]=limit;
  p[s]=(norm<1e-6f||limit<=guard)?make_float4(0,0,-10,0):make_float4(px/norm,py/norm,(limit-tail*rem-guard)/norm,0);
 }
}
__global__ void normalize(const float4 *tmp,const float* low,float4 *p,float tail){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=120)return;
 float4 w=tmp[i];float l=low[i/15];
 p[i]=(w.z<1e-6f||l<=guard)?make_float4(0,0,-10,0):make_float4(w.x/w.z,w.y/w.z,(l-tail*w.w-guard)/w.z,0);
}
__global__ void independent(const float4* p,const float4 *meta,unsigned *mask,int n){
 int lane=threadIdx.x&31,b=(blockIdx.x*128+threadIdx.x)/32;
 if(b>=n)return;float4 r=meta[b];bool keep=false;
 #pragma unroll
 for(int i=0;i<4;i++){
  int j=lane+i*32;
  if(j<120){float4 a=p[j];keep|=(fmaf(a.x,r.x,fmaf(a.y,r.y,r.z))+0.00015f>=a.z);}
 }
 bool yes=__any_sync(0xffffffff,keep);if(!lane)mask[b]=yes;
}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Full { Rec header;Params args;};
struct Scene{
 OptixTraversableHandle handle;
 Params* launch;OptixShaderBindingTable sbt;
 void make(RT& rt,const vector<float4>& meta,float4 *planes,unsigned *mask,S st,bool crop){
  vector<float3> v;
  for(unsigned i=0;i<meta.size();i++){
    auto a=meta[i];float shift=(int(i/32)-16)*12.f;
    auto vertex=[&](float x,float y){v.push_back(make_float3(x+shift,y,2.f-a.z-a.x*x-a.y*y));};
    float len=sqrtf(a.x*a.x+a.y*a.y);
    // For normalized directions with a dot dir >= .75 - r, r <= .02,
    // len <= 1.01, the axial component is above .7227. At x <= 1
    // this triangle retains tangential room >= .75.
    if(crop&&len>.3f&&len<=1.01f&&a.z<=.02f){
     float x=a.x/len,y=a.y/len;
     auto rot=[&](float r,float m){vertex(x*r-y*m,y*r+x*m);};
     rot(.70f,-1.1f);rot(.70f,1.1f);rot(1.70f,0.f);
    }else{vertex(-1.25f,-1.25f);vertex(3.75f,-1.25f);vertex(-1.25f,3.75f);}
  }
  CUdeviceptr verts=(CUdeviceptr)alloc(v.size(),v.data());U flags=OPTIX_GEOMETRY_FLAG_NONE;
  OptixBuildInput bi={};bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;auto& tri=bi.triangleArray;
  tri.vertexBuffers=&verts;tri.numVertices=v.size();tri.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;
  tri.flags=&flags;tri.numSbtRecords=1;
  OptixAccelBuildOptions bo={};bo.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  bo.operation=OPTIX_BUILD_OPERATION_BUILD;OptixAccelBufferSizes sizes;
  O(optixAccelComputeMemoryUsage(rt.ctx,&bo,&bi,1,&sizes));
  auto temp=(CUdeviceptr)alloc<char>(sizes.tempSizeInBytes),gas=(CUdeviceptr)alloc<char>(sizes.outputSizeInBytes);
  O(optixAccelBuild(rt.ctx,st,&bo,&bi,1,temp,sizes.tempSizeInBytes,gas,sizes.outputSizeInBytes,&handle,nullptr,0));
  C(cudaStreamSynchronize(st));C(cudaFree((void*)temp));C(cudaFree((void*)verts));
  Params param={handle,planes,mask,int(crop)};launch=alloc(1,&param);
  Full item={rt.saved,param};sbt=rt.sbt;sbt.raygenRecord=(CUdeviceptr)alloc(1,&item);
 }
};
struct Work{
 S st;int blocks,n,ctx,pitch;bool shard;unsigned *tm;float tail=0;
 int *page,*past,*vis,*tree,*seeds;half *q,*k;float *out,*low;float4 *planes,*tmp,*meta;
 unsigned *direct,*votes;RT *opt,*fixed;
 Scene full,crop;
 void init(string id,S stream,RT *o,RT *f){
  st=stream;opt=o;fixed=f;
  ifstream z("build/"+id+".bin",ios::binary);
  auto read=[&](void*p,size_t bytes){z.read((char*)p,bytes);assert(z);};
  read(&ctx,4);read(&n,4);pitch=((n+575)/576)*576;shard=ctx!=128;blocks=n/64;assert(blocks*64==n);
  vector<half> hq(4096),hk(n*128);vector<float4> m(blocks);vector<int> idx(2048);
  read(hq.data(),8192);read(hk.data(),n*256);read(m.data(),blocks*16);read(idx.data(),8192);assert(z.peek()==EOF);
  for(auto a:m)tail=max(tail,a.w);
  vector<int> table(256),t(128,0);for(int i=0;i<256;i++)table[i]=shard?i/2:i;
  int p=ctx*1024;page=alloc(table.size(),table.data());past=alloc(1,&p);vis=alloc(8,t.data());tree=alloc(128,t.data());seeds=alloc(2048,idx.data());
  q=alloc(hq.size(),hq.data());k=alloc(hk.size(),hk.data());out=alloc<float>(pitch*8);tm=alloc<unsigned>(blocks);low=alloc<float>(8);
  planes=alloc<float4>(120);tmp=alloc<float4>(120);meta=alloc(m.size(),m.data());
  direct=alloc<unsigned>(blocks);votes=alloc<unsigned>(120*((blocks+31)/32));
  C(cudaDeviceSynchronize());
  if(f){full.make(*f,m,planes,votes,st,false);crop.make(*f,m,planes,votes,st,true);}
 }
 void prepare(){shortform<<<8,480,0,st>>>(q,meta,seeds,planes,low,tail);}
 void oldprep(){
  C(cudaMemsetAsync(low,0,32,st));forms<<<120,32,0,st>>>(q,meta,seeds,tmp,low);
  normalize<<<1,128,0,st>>>(tmp,low,planes,tail);
 }
 void mask(){independent<<<(blocks+3)/4,128,0,st>>>(planes,meta,direct,blocks);}
 void rt(int mode){
  auto& v=mode==2?crop:full;bool sb=mode!=0;
  RT& r=sb?*fixed:*opt;
  O(optixLaunch(r.pipe,st,sb?0:(CUdeviceptr)v.launch,sb?0:sizeof(Params),sb?&v.sbt:&r.sbt,120*((blocks+31)/32),1,1));
 }
 void run(string name){
  #define INPUT q,k,page,vis,out,q,past,tree,pitch,512,128,576*128,576,(shard?0:-1),0
  if(name=="H19"){C(ref19(INPUT,19,st));return;}
  if(name=="TC"){prepare();TensorMask<<<(blocks+15)/16,128,0,st>>>(planes,meta,tm,blocks);
    if(shard)masked<true,4,1,1,1,1,2><<<blocks+2,128,0,st>>>(INPUT,meta,planes,tm);
    else masked<false,4,1,1,1,1,2><<<blocks+2,128,0,st>>>(INPUT,meta,planes,tm);
    return;}
  if(name=="base"){{if(shard)score11<true,4,1,1,1,1><<<blocks+2,128,0,st>>>(INPUT);else score11<false,4,1,1,1,1><<<blocks+2,128,0,st>>>(INPUT);}return;}
  if(name=="old"){oldprep();name="inner";}
  if(name=="prepare"){prepare();return;}
  if(name=="onlyRT"){rt(0);return;}if(name=="onlySBT"){rt(1);return;}if(name=="onlyCrop"){rt(2);return;}
  if(name=="onlyCUDA"){mask();return;}
  if(name!="ready"&&name!="RTready"&&name!="inner")prepare();
  if(name=="inline"||name=="inner"){if(shard)masked<true,4,1,1,1,1,1><<<blocks+2,128,0,st>>>(INPUT,meta,planes,nullptr);else masked<false,4,1,1,1,1,1><<<blocks+2,128,0,st>>>(INPUT,meta,planes,nullptr);}
  else if(name=="ready"||name=="split"){
   if(name=="split")mask();
   {if(shard)masked<true,4,1,1,1,1,2><<<blocks+2,128,0,st>>>(INPUT,meta,planes,direct);else masked<false,4,1,1,1,1,2><<<blocks+2,128,0,st>>>(INPUT,meta,planes,direct);}
  }else{
    if(name!="RTready")rt(name=="RT"?0:(name=="SBT"?1:2));
    if(name=="cert"){if(shard)masked<true,4,1,1,1,1,4><<<blocks+2,128,0,st>>>(INPUT,meta,planes,votes);else masked<false,4,1,1,1,1,4><<<blocks+2,128,0,st>>>(INPUT,meta,planes,votes);}
    else {if(shard)masked<true,4,1,1,1,1,3><<<blocks+2,128,0,st>>>(INPUT,meta,planes,votes);else masked<false,4,1,1,1,1,3><<<blocks+2,128,0,st>>>(INPUT,meta,planes,votes);}
  }
  C(cudaPeekAtLastError());
  #undef INPUT
 }
};
vector<float> extract(Work &w){
 auto full=get(w.out,w.pitch*8);vector<float> flat(w.n*8);
 for(int i=0;i<8;i++)memcpy(flat.data()+w.n*i,full.data()+w.pitch*i,4*w.n);
 return flat;
}
vector<int> top(const vector<float>& x,int n){
 vector<int> out,tmp(n);for(int i=0;i<8;i++){
   iota(tmp.begin(),tmp.end(),n*i);
   partial_sort(tmp.begin(),tmp.begin()+512,tmp.end(),[&](int a,int b){return x[a]==x[b]?a<b:x[a]>x[b];});
   out.insert(out.end(),tmp.begin(),tmp.begin()+512);
 }
 return out;
}
int main(int argc,char**argv){
 assert(argc==2);string out=argv[1];
 int devs;C(cudaGetDeviceCount(&devs));assert(devs==1);cudaDeviceProp prop;C(cudaGetDeviceProperties(&prop,0));
 assert(prop.pciBusID==5&&prop.pciDeviceID==0&&prop.major==7&&prop.minor==5&&prop.multiProcessorCount==68);
 cout<<"device "<<prop.name<<" PCI "<<prop.pciBusID<<" SM "<<prop.multiProcessorCount<<endl;
 C(cudaSetDevice(0));S s;C(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
 if(out=="ncu"){
   Work w;w.init("512flat",s,nullptr,nullptr);
   for(string name:{"base","split","inline","ready"}){w.run(name);C(cudaStreamSynchronize(s));}
   return 0;
 }
 auto lib=dlopen("../qwen4-35b-sm75-tp2-20261204/performance/tp2-window19-aux-1216/qsa12.so",RTLD_NOW|RTLD_LOCAL);
 if(!lib){cerr<<dlerror()<<endl;return 9;}ref19=(Fn)dlsym(lib,"run12");assert(ref19);
 RT normal,fixed;normal.init(false);fixed.init(true);

 if(out=="ncurt"){
   for(string id:{"512flat","512flat99","512random99"}){
     Work w;w.init(id,s,&normal,&fixed);
     cout<<"begin counters "<<id<<endl;
     for(string name:{"base","inline","crop","cert"}){
       w.run(name);C(cudaStreamSynchronize(s));
     }
   }
   return 0;
 }
 cudaEvent_t a,b;C(cudaEventCreate(&a));C(cudaEventCreate(&b));
 ofstream csv(out+".csv"),acc(out+"-bits.csv"),dbg(out+"-meta.csv");
 csv<<"case,name,rep,us\n";
 acc<<"case,name,rep,nblocks,skipped,mask_extra_kept,mask_extra_skipped,score_diff_kept,top_id_diff,top_value_bitdiff\n";
 dbg<<"case,row,tau,top512_min,margin,min_t\n";
 mt19937 rng(2080);
 for(string id:{"128Bflat","128Brandom","256flat","256random","512flat","512flat50","512flat90","512flat99","512medium","512medium90","512medium99","512tight","512tight50","512tight90","512tight99","512random","512random99"}){
  Work w;w.init(id,s,&normal,&fixed);
  w.run("H19");w.prepare();w.mask();C(cudaStreamSynchronize(s));
  auto ref=extract(w);auto gold=top(ref,w.n);auto exact=get(w.direct,w.blocks);
  auto tau=get(w.low,8);auto pl=get(w.planes,120);
  for(int row=0;row<8;row++){
    float minT=1e20f;for(int z=0;z<15;z++)minT=min(minT,pl[row*15+z].z);
    float threshold=ref[gold[row*512+511]];
    dbg<<id<<","<<row<<","<<tau[row]<<","<<threshold<<","<<threshold-tau[row]<<","<<minT<<endl;
    assert(tau[row]<=threshold);
  }
  cout<<id<<" cuda skip "<<count(exact.begin(),exact.end(),0u)<<"/"<<w.blocks<<endl;
  vector<string> names={"base","prepare","old","inline","inner","split","ready","RT","SBT","crop","cert","onlyCrop"};
  names={"H19","base","TC","inline","split","SBT","crop","cert","RT"};
  map<string,cudaGraphExec_t> graphs;
  vector<string> plain=names;
  for(string key:plain){
   if(key=="SBT"||key=="crop"||key=="cert"||key=="RT")continue;
   w.run(key);C(cudaStreamSynchronize(s));
   cudaGraph_t g;C(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));w.run(key);C(cudaStreamEndCapture(s,&g));
   C(cudaGraphInstantiate(&graphs["G"+key],g,0));C(cudaGraphDestroy(g));names.push_back("G"+key);
  }
  auto launch=[&](const string& name){if(name[0]=='G'){C(cudaGraphLaunch(graphs.at(name),s));}else w.run(name);};
  for(int rep=0;rep<2;rep++)for(auto name:names){
   if(name=="prepare"||name.substr(0,4)=="only")continue;
   C(cudaMemsetAsync(w.out,255,w.pitch*8*4,s));C(cudaMemsetAsync(w.votes,0x55,120*((w.blocks+31)/32)*4,s));
   launch(name);C(cudaStreamSynchronize(s));
   auto pred=extract(w);auto answer=top(pred,w.n);
   vector<unsigned> keep=exact;bool isrt=name=="RT"||name=="SBT"||name=="crop"||name=="cert";
   if(isrt){
    auto votes=get(w.votes,120*((w.blocks+31)/32));
    for(int j=0;j<w.blocks;j++){
     unsigned v=0;for(int h=0;h<120;h++)v|=votes[(j/32)*120+h];
     keep[j]=(v>>(j&31))&1u;if(name=="cert")keep[j]|=exact[j];
    }
   }else if(name=="base"||name=="Gbase"||name=="H19"||name=="GH19")fill(keep.begin(),keep.end(),1u);
   else if(name=="TC"||name=="GTC")keep=get(w.tm,w.blocks);
   int de=0,dk=0,di=0,db=0,ds=0;
   for(int j=0;j<w.blocks;j++){de+=keep[j]>exact[j];dk+=keep[j]<exact[j];}
   for(int i=0;i<w.n*8;i++){
    float target=keep[i%w.n/64]?ref[i]:0.f;
    ds+=memcmp(&target,&pred[i],4)!=0;
   }
   for(int i=0;i<4096;i++){di+=answer[i]!=gold[i];db+=memcmp(&pred[answer[i]],&ref[gold[i]],4)!=0;}
   acc<<id<<","<<name<<","<<rep<<","<<w.blocks<<","<<count(keep.begin(),keep.end(),0u)<<","<<de<<","<<dk<<","<<ds<<","<<di<<","<<db<<endl;
   if(di||db||ds)cerr<<"MISMATCH "<<name<<" "<<di<<" "<<db<<" "<<ds<<endl;
  }
  for(int rep=-4;rep<31;rep++){
   shuffle(names.begin(),names.end(),rng);
   for(auto name:names){
    C(cudaEventRecord(a,s));for(int j=0;j<12;j++)launch(name);C(cudaEventRecord(b,s));C(cudaEventSynchronize(b));float ms;
    C(cudaEventElapsedTime(&ms,a,b));if(rep>=0)csv<<id<<","<<name<<","<<rep<<","<<ms*1000/12<<"\n";
   }
  }
  csv.flush();for(auto& it:graphs)C(cudaGraphExecDestroy(it.second));
 }
 cout<<"success"<<endl;
}
