#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <fstream>
#include <cassert>
#include <vector>
#include <iostream>
#include <dlfcn.h>
using P=void*;
using Call=int(*)(P,P,P,int,P,P,P,P,P,P,P,P,P,int,cudaStream_t);
void ck(int v){if(v){fprintf(stderr,"cuda error %d %s\n",v,cudaGetErrorString((cudaError_t)v));exit(2);}}
P alloc(size_t s){P p;ck(cudaMalloc(&p,s));return p;}
P load(const std::string &path,size_t n){
  std::ifstream f(path,std::ios::binary|std::ios::ate);assert(f.good()&&size_t(f.tellg())==n);
  f.seekg(0); std::vector<char>b(n); assert(f.read(b.data(),n));
  P v=alloc(n); ck(cudaMemcpy(v,b.data(),n,cudaMemcpyHostToDevice)); return v;
}
Call bindfn(void* h,const char* s){auto f=(Call)dlsym(h,s);assert(f);return f;}
int main(int argc,char**argv){
 assert(argc==2);
 int rank=std::stoi(argv[1]);assert(rank==0||rank==1);
 int idx=-1;ck(cudaDeviceGetByPCIBusId(&idx,rank?"0000:84:00.0":"0000:83:00.0"));
 ck(cudaSetDevice(idx));
 cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,idx));
 std::cerr<<prop.name<<" PCI "<<prop.pciBusID<<" rank "<<rank<<"\n";
 assert(prop.pciBusID==131+rank && prop.major==7 && prop.minor==5);
 auto h=dlopen(R6 "/h12_pairmix.so",RTLD_NOW|RTLD_LOCAL);
 auto b=dlopen(HERE "/../kernels/pair16.so",RTLD_NOW|RTLD_LOCAL);
 auto g=dlopen(HERE "/../kernels/w2addr.so",RTLD_NOW|RTLD_LOCAL);
 assert(h&&b&&h!=b&&g&&g!=b&&g!=h);
 auto old13=bindfn(h,"paired13"),old2=bindfn(h,"paired2"),cap13=bindfn(b,"paired13"),new2=bindfn(g,"paired2");
 const size_t sizes[]={256,256,1024,256,32768,32768,268435456,4194304,134217728,2097152,42467328,5308416,324,21233664,2654208,324};
 P act=alloc(32768),act2=alloc(32768),out=alloc(32768),o2=alloc(32768);
 int i=0;
 for(std::string label:{"jsonedit","diffedit","last"}){
   std::string dir=SAMPLES "/sample-"+label+"-"+std::to_string(rank);
   std::string mask=HERE "/route-"+label+"-"+std::to_string(rank);
   int off=-1;assert(std::ifstream(dir+"/offset")>>off);assert(off==0);
   P a[16];for(int j=0;j<16;++j)a[j]=load(dir+"/"+std::to_string(j),sizes[j]);
   P p=load(mask+".plan",1024),c=load(mask+".cnt",24);
   auto run=[&](){
     ck(old13(p,c,a[3],off,a[4],a[6],a[7],a[10],a[11],a[12],act,nullptr,nullptr,110001,0));
     ck(old2(p,c,a[3],off,act,a[8],a[9],a[13],a[14],a[15],a[1],out,nullptr,111182,0));
     ck(cap13(p,c,a[3],off,a[4],a[6],a[7],a[10],a[11],a[12],act2,nullptr,nullptr,110001,0));
     ck(new2(p,c,a[3],off,act,a[8],a[9],a[13],a[14],a[15],a[1],o2,nullptr,111182,0));
     ck(cudaDeviceSynchronize());
   };
   if(i++==0)run();
   run();
   std::vector<char> orig(32768),test(32768);
   ck(cudaMemcpy(orig.data(),act,32768,cudaMemcpyDeviceToHost));
   ck(cudaMemcpy(test.data(),act2,32768,cudaMemcpyDeviceToHost));assert(orig==test);
   ck(cudaMemcpy(orig.data(),out,32768,cudaMemcpyDeviceToHost));
   ck(cudaMemcpy(test.data(),o2,32768,cudaMemcpyDeviceToHost));assert(orig==test);
   std::cerr<<label<<" act bitwise OK\n";
   for(P x:a)ck(cudaFree(x));
   ck(cudaFree(p));ck(cudaFree(c));
 }
 return 0;
}
