#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <fstream>
#include <cassert>
#include <vector>
#include <iostream>
using P=void*;
extern "C" int prepare13(P,P,P,P,cudaStream_t);
extern "C" int w13(P,P,P,int,P,P,P,P,P,P,P,P,int,cudaStream_t);
extern "C" int w2(P,P,P,int,P,P,P,P,P,P,P,P,int,cudaStream_t);
extern "C" int combine(P,P,P,P,P,cudaStream_t);
void ck(int v){if(v){fprintf(stderr,"cuda error %d %s\n",v,cudaGetErrorString((cudaError_t)v));exit(2);}}
P alloc(size_t s){P p;ck(cudaMalloc(&p,s));return p;}
int main(int argc,char**argv){
 assert(argc==3);
 std::string dir=argv[1];
 int idx=std::stoi(argv[2]);
 assert(idx==0||idx==1);
 ck(cudaSetDevice(idx));
 cudaDeviceProp prop;ck(cudaGetDeviceProperties(&prop,idx));
 std::cerr<<prop.name<<"\n";
 assert(prop.major==7 && prop.minor==5);
 int off;assert(std::ifstream(dir+"/offset")>>off);
 P a[16];for(int i=0;i<16;++i){
  auto path=dir+"/"+std::to_string(i);
  std::ifstream f(path,std::ios::binary|std::ios::ate);assert(f.good());
  size_t n=f.tellg();assert(n>0&&n<=268435456);
  f.seekg(0);std::vector<char>b(n);assert(f.read(b.data(),n));
  a[i]=alloc(n);ck(cudaMemcpy(a[i],b.data(),n,cudaMemcpyHostToDevice));
 }
 P plan=alloc(1024),count=alloc(4),ab=alloc(65536),y=alloc(262144),out=alloc(32768);
 for(int i=0;i<3;i++){
  ck(prepare13(a[0],a[2],plan,count,0));
  ck(w13(plan,count,a[3],off,a[4],a[6],a[7],a[10],a[11],a[12],ab,ab,4,0));
  ck(w2(plan,count,a[3],off,a[5],a[8],a[9],a[13],a[14],a[15],a[1],y,21,0));
  ck(combine(a[0],a[2],a[1],y,out,0));ck(cudaDeviceSynchronize());
 }
 int n;ck(cudaMemcpy(&n,count,4,cudaMemcpyDeviceToHost));assert(n>=8&&n<=64);
 std::cout<<"unique "<<n<<" offset "<<off<<std::endl;
}
