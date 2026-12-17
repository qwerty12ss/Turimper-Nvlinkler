#include <cstring>
#include "rt.h"
#include "masked.h"
#include <iomanip>
#include <numeric>
using Fn=int(*)(const half*,const half*,const int*,const int*,float*,const half*,const int*,const int*,int,int,int,int,int,int,int,int,S);
template<typename T> vector<T> readv(ifstream& f,int n){
 vector<T> a(n);f.read((char*)a.data(),n*sizeof(T));assert(f.good());return a;
}
template<class T> T* upload(const vector<T>& a){return alloc(a.size(),a.data());}
__global__ void dot(const half *c,const half *a,float *out,int d){
 unsigned warp=threadIdx.x/32+blockIdx.x*4,g=warp>>3,h=warp&7;
 wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> v;
 wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> w;
 wm::fragment<wm::accumulator,16,16,16,float> z;
 wm::fill_fragment(z,0.f);
 for(unsigned i=0;i<d;i+=16){
  wm::load_matrix_sync(v,c+g*16*d+i,d);
  wm::load_matrix_sync(w,a+h*16*d+i,d);
  wm::mma_sync(z,v,w,z);
 }
 wm::store_matrix_sync(out+g*16*128+h*16,z,128,wm::mem_row_major);
}
__global__ void gate(const float *z,const float2*rr,const float2*t,unsigned *keep){
 int i=blockIdx.x,j=threadIdx.x;
 float2 b=rr[i];bool can=false;
 if(j<120){
  float2 a=t[j];float score=z[i*128+j]+b.x+b.y*a.x+a.y;
  can=!(score < -.04f);
 }
 int v=__syncthreads_or(can);
 if(j==0)keep[i]=v;
}
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Item{Rec header;Params params;};
struct Gas{
 OptixShaderBindingTable sbt;
 CUdeviceptr gas,verts_d,tmp_d;
 size_t bytes;float build_us;
 void make(RT& rt,const vector<half>& c,const float *a,int d,int n,int pairs,float *src,float *dst,S st,cudaEvent_t start,cudaEvent_t stop){
  float M=0;for(auto u:c)M=max(M,fabsf(__half2float(u)));assert(M>0);
  vector<float3> verts;verts.reserve(n*pairs*3);
  for(int g=0;g<n;g++)for(int j=0;j<pairs;j++){
   int u=g*pairs+j;float cx=__half2float(c[g*d+j*2])/M,cy=__half2float(c[g*d+j*2+1])/M;
   auto add=[&](float x,float y){verts.push_back(make_float3(x+(u%192-96)*6.f,y+(u/192-96)*6.f,4.f+cx*x+cy*y));};
   add(-1.25f,-1.25f);add(3.75f,-1.25f);add(-1.25f,3.75f);
  }
  CUdeviceptr dev=(CUdeviceptr)upload(verts);U flags=OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  OptixBuildInput bi={};bi.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;auto& tri=bi.triangleArray;
  tri.vertexBuffers=&dev;tri.numVertices=verts.size();tri.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;tri.flags=&flags;tri.numSbtRecords=1;
  OptixAccelBuildOptions bo={};bo.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  bo.operation=OPTIX_BUILD_OPERATION_BUILD;OptixAccelBufferSizes sizes;
  O(optixAccelComputeMemoryUsage(rt.ctx,&bo,&bi,1,&sizes));
  auto tmp=(CUdeviceptr)alloc<char>(sizes.tempSizeInBytes); bytes=sizes.outputSizeInBytes;gas=(CUdeviceptr)alloc<char>(bytes);
  OptixTraversableHandle h;
  C(cudaEventRecord(start,st));
  O(optixAccelBuild(rt.ctx,st,&bo,&bi,1,tmp,sizes.tempSizeInBytes,gas,bytes,&h,nullptr,0));
  C(cudaEventRecord(stop,st));C(cudaEventSynchronize(stop));C(cudaEventElapsedTime(&build_us,start,stop));build_us*=1000;
  tmp_d=tmp;verts_d=dev;
  Params obj={h,a,src,dst,M,d,pairs};Item rec={rt.saved,obj};sbt=rt.sbt;sbt.raygenRecord=(CUdeviceptr)alloc(1,&rec);
 }
 void launch(RT& rt,S st,int n){
  O(optixLaunch(rt.pipe,st,0,0,&sbt,n*120,1,1));
 }
 ~Gas(){C(cudaFree((void*)tmp_d));C(cudaFree((void*)verts_d));C(cudaFree((void*)gas));C(cudaFree((void*)sbt.raygenRecord));}
};
int main(int argc,char**argv){
 assert(argc==2);int count;C(cudaGetDeviceCount(&count));assert(count==1);char bus[32];C(cudaDeviceGetPCIBusId(bus,32,0));assert(string(bus)=="0000:05:00.0");
 S st;C(cudaStreamCreate(&st));cudaEvent_t start,stop;C(cudaEventCreate(&start));C(cudaEventCreate(&stop));
 string path="../qwen4-35b-sm75-tp2-20261204/performance/tp2-rtreal-1216/";
 auto load=[&](string name){auto lib=dlopen((path+name+".so").c_str(),RTLD_NOW);assert(lib);auto f=(Fn)dlsym(lib,"run12");assert(f);return f;};
 auto ref=load("qsa12"),late=load("qsa19");RT rt;rt.init();
 ifstream file("root");string root;file>>root;
 ofstream out(string(argv[1])+".csv"),bits(string(argv[1])+"-check.csv");
 out<<"k,layer,D,B,round,kind,us\n";
 bits<<"k,layer,D,B,kind,oracle_keep,kept,mask_diff,score_diff,miss,delta_max,gas_bytes,build_us\n";
 mt19937 gen(2080);
 auto z=alloc<float>(140000*8);vector<int> table(256);iota(table.begin(),table.end(),0);int *t=upload(table);
 for(int k:{128,256,512})for(int l=0;l<10;l++){
  ifstream f(root+"/"+to_string(k)+"-"+to_string(l)+".bin",ios::binary);
  auto head=readv<int>(f,3);int B=head[2],pad=(B+15)&~15,N=k*256,rank=k==128?-1:0;assert(head[0]==k&&head[1]==l);
  auto m=readv<int>(f,144);int width=m[3];auto meta=upload(m);
  auto keys=readv<half>(f,N*128);keys.resize((N+576)*128);auto K=upload(keys);
  auto q=upload(readv<half>(f,4096)),tail=upload(readv<half>(f,1024));
  auto ideal=readv<U>(f,B);auto oracle=upload(ideal);auto tau=readv<float>(f,8);
  auto original=[&](Fn fn,int id){assert(!fn(q,K,t,meta+8,z,tail,meta,meta+16,width,512,128,576*128,576,rank,0,id,st));};
  auto masked=[&](U*mask){
   if(rank<0)score19<false,4,1,1,1,1,2,1><<<(width+63)/64+2,128,0,st>>>(q,K,t,meta+8,z,tail,meta,meta+16,width,512,128,576*128,576,rank,0,mask);
   else score19<true,4,1,1,1,1,2,1><<<(width+63)/64+2,128,0,st>>>(q,K,t,meta+8,z,tail,meta,meta+16,width,512,128,576*128,576,rank,0,mask);
  };
  C(cudaMemsetAsync(z,0,width*8*4,st));original(ref,19);C(cudaStreamSynchronize(st));auto truth=get(z,width*8);
  for(int D:{16,32,64}){
   if(getenv("VALIDATE")&&D!=16)return 0;
   auto hc=readv<half>(f,pad*D),ha=readv<half>(f,128*D);
   auto c=upload(hc),a=upload(ha);vector<float> vf(ha.size());for(int j=0;j<ha.size();j++)vf[j]=__half2float(ha[j]);
   auto af=upload(vf);for(int j=0;j<128;j++)ha[j*D]=ha[j*D+1]=__float2half(0.f);
   auto az=upload(ha);
   auto hr=readv<float2>(f,B),ht=readv<float2>(f,120);auto r=upload(hr),b=upload(ht);
   auto expectation=readv<U>(f,B);auto upper=readv<float>(f,B*120);
   assert(pad%16==0);auto temp=alloc<float>(pad*128+128),dst=alloc<float>(pad*128+128);C(cudaMemset(temp+pad*128,0x55,512));C(cudaMemset(dst+pad*128,0x55,512));auto mask=alloc<U>(B);
   Gas full,mix;
   full.make(rt,hc,af,D,B,D/2,temp,dst,st,start,stop);
   mix.make(rt,hc,af,D,B,1,temp,dst,st,start,stop);
   auto verify=[&](){
    for(auto ptr:{temp,dst})for(auto v:get((unsigned*)(ptr+pad*128),128))assert(v==0x55555555u);
    for(Gas* o:{&full,&mix}){
     auto e=get((Item*)o->sbt.raygenRecord,1)[0].params;
     if(e.a!=af||e.dst!=dst||e.d!=D||e.base!=temp||e.pairs!=(o==&full?D/2:1)){
       cerr<<"SBT changed "<<e.a<<" "<<e.dst<<" "<<e.d<<" "<<e.base<<" "<<e.pairs<<endl;exit(22);
     }
    }
   };
   verify();
   auto filter=[&](int j){
    if(j==0)dot<<<pad/8,128,0,st>>>(c,a,dst,D);
    if(j==1){full.launch(rt,st,B);static bool once=true;if(once){C(cudaStreamSynchronize(st));once=false;}}
    if(j==2){dot<<<pad/8,128,0,st>>>(c,az,temp,D);mix.launch(rt,st,B);}
    gate<<<B,128,0,st>>>(dst,r,b,mask);
   };
   vector<string> names={"tc","rt","mix","tc_score","rt_score","mix_score","qsa12","qsa19","oracle"};
   auto run=[&](int j){
    if(j<6){filter(j%3);if(j>=3)masked(mask);}
    if(j==6)original(ref,19);
    if(j==7)original(late,2);
    if(j==8)masked(oracle);
   };
   for(int j:{4,5,3,7,8}){
    C(cudaMemsetAsync(z,0,width*8*4,st));C(cudaMemsetAsync(dst,0xff,pad*128*4,st));run(j);C(cudaStreamSynchronize(st));verify();
    auto scores=get(z,width*8);vector<U> flags=j==8?ideal:j==7?vector<U>(B,1):get(mask,B);
    int bad=0,miss=0,diff=0;float err=0;
    for(int u=0;u<B;u++)diff+=(j<6&&flags[u]!=expectation[u]);
    for(int row=0;row<8;row++)for(int h=0;h<width;h++){
      int idx=width*row+h;
      bool dropped=h<B*64&&!flags[h/64];
      miss+=dropped&&truth[idx]>=tau[row];
      float v=dropped?0:truth[idx];bad+=memcmp(&v,&scores[idx],sizeof(float))!=0;
    }
    if(j<6){
     auto dots=get(dst,B*128);
     for(int u=0;u<B;u++)for(int h=0;h<120;h++){
       float v=dots[u*128+h]+hr[u].x+hr[u].y*ht[h].x+ht[h].y;
       assert(isfinite(v));err=max(err,fabsf(v-upper[u*120+h]));
     }
    }
    auto gas=j==4?&full:j==5?&mix:nullptr;
    bits<<k<<','<<4*l+3<<','<<D<<','<<B<<','<<names[j]<<','<<accumulate(ideal.begin(),ideal.end(),0)<<','<<accumulate(flags.begin(),flags.end(),0)<<','<<diff<<','<<bad<<','<<miss<<','<<err<<','<<(gas?gas->bytes:0)<<','<<(gas?gas->build_us:0)<<endl;
    assert(!bad&&!miss&&err<.04f);
   }
   vector<int> order{0,1,2,3,4,5,6,7,8};
   for(int it=-2;it<11;it++){
    shuffle(order.begin(),order.end(),gen);
    for(int j:order){
     int reps=(j%3==1&&j<6)?2:8;C(cudaEventRecord(start,st));
     for(int ct=0;ct<reps;ct++)run(j);
     C(cudaEventRecord(stop,st));C(cudaEventSynchronize(stop));float ms;C(cudaEventElapsedTime(&ms,start,stop));
     if(it>=0)out<<k<<','<<4*l+3<<','<<D<<','<<B<<','<<it<<','<<names[j]<<','<<ms*1000/reps<<'\n';
    }
   }
   for(void* d:vector<void*>{c,a,af,az,r,b,temp,dst,mask})C(cudaFree(d));
  }
  out.flush();cout<<k<<" layer "<<4*l+3<<endl;
  for(void* d:vector<void*>{q,K,tail,oracle,meta})C(cudaFree(d));
 }
}
