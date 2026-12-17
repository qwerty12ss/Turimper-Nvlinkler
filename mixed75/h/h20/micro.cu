#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <dlfcn.h>
#include <cassert>
#include <string>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <random>
using std::vector;
using std::string;
void check(int e){if(e){fprintf(stderr,"CUDA %d %s\n",e,cudaGetErrorString((cudaError_t)e));exit(2);}}
template<class F> void sym(void*h,F&f,const char*name){
 f=(F)dlsym(h,name);assert(f);
}
vector<int> readfile(const string&path,int n){
 vector<int> v(n);std::ifstream f(path,std::ios::binary);
 assert(f.read((char*)v.data(),4*n)&&f.peek()==EOF);return v;
}
int *device(int n,int *src=nullptr){
 int*d=nullptr;check(cudaMalloc(&d,4*n));
 if(src)check(cudaMemcpy(d,src,4*n,cudaMemcpyHostToDevice));else check(cudaMemset(d,0,4*n));return d;
}
constexpr int N=256;
struct Run{
 int v,population;
 int (*pool)(int,const void*,cudaStream_t)=nullptr;
 int (*snapshot)(void*)=nullptr;
 vector<int> seed;
 int (*extra)(int,const float*,const float*,cudaStream_t);
 int (*read)(void*,int);
 int (*prior)(void*);
 float theta[32],zero[128]={};
 int (*prop19)(int*,const int*,const float*,const float*,int*,cudaStream_t,const int*);
 int (*init)(cudaStream_t);
 int (*setup)(int,int,const float*);
 int (*cfg)(int),(*mode)(int);
 int (*start)(int,const float*,cudaStream_t);
 int (*prop)(int*,const int*,const float*,const float*,int*,cudaStream_t);
 int (*walk)(const int*,const int*,const int*,int*,int*,int*,int*,cudaStream_t);
 cudaGraphExec_t exec;
 cudaEvent_t beg,end;
 Run(const string&path,int version):v(version){
  void*h=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
  if(!h){fprintf(stderr,"%s\n",dlerror());exit(3);}
  sym(h,init,"reset_policy");sym(h,setup,"config10");sym(h,cfg,"config12");sym(h,mode,"config13");
  sym(h,start,"config17");
  if(version!=0){sym(h,pool,"configPool");sym(h,snapshot,"snapshotPool");}
  population=version>1?version:0;
  if(population)seed=readfile("lab/seed"+std::to_string(population),1156);
  if(v>=0){sym(h,prop19,"propose_tree");sym(h,extra,"config19");sym(h,read,"snapshot19");}
  else {sym(h,prop,"propose_tree");sym(h,prior,"read17");}
  sym(h,walk,"walk_tree");
  check(cudaEventCreate(&beg));check(cudaEventCreate(&end));
 }
 void reset(const vector<int>&f,cudaStream_t st){
  check(init(st));check(setup(3,0,(const float*)f.data()));check(cfg(38));check(mode(1));
  check(start(3,(const float*)f.data()+60,st));
  if(v>=0)check(extra(11,theta,zero,st));
  if(pool)check(pool(population,seed.data(),st));
  check(cudaStreamSynchronize(st));
 }
 void step(int*row,int*out,int*stats,cudaStream_t st){
  int*tokens=row+2152;
  if(v>=0)check(prop19(out,row,(const float*)(row+112),(const float*)(row+1904),tokens+1,st,tokens));
  else check(prop(out,row,(const float*)(row+112),(const float*)(row+1904),tokens+1,st));
  check(walk(out,row+2144,tokens,out+128,out+136,out+144,stats,st));
 }
};
int main(int argc,char**argv){
 assert(argc==7);
 int id=-1;check(cudaDeviceGetByPCIBusId(&id,argv[1]));check(cudaSetDevice(id));
 cudaDeviceProp pr;check(cudaGetDeviceProperties(&pr,id));assert(pr.major==7&&pr.minor==5);
 int option=atoi(argv[2]);
 auto flags=readfile(argv[3],605),inputs=readfile(argv[4],N*2169);
 int*raw=device(N*2169,inputs.data()),*out=device(N*145),*stats=device(20);
 cudaStream_t st;check(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));

 vector<Run> runs;
 vector<int> ref;int prev[128]={};
 std::vector<int> order;
 for(int k: {0,1,2,4,8,16,32}){
  if(option>0 && k!=option)continue;
  order.push_back(runs.size());
  runs.emplace_back(argv[k==0?5:6],k);
  auto&r=runs.back();
  auto theta=readfile("lab/theta",32);memcpy(r.theta,theta.data(),128);
  r.reset(flags,st);
  cudaGraph_t g;check(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
  for(int i=0;i<N;i++)r.step(raw+2169*i,out+145*i,stats,st);
  check(cudaStreamEndCapture(st,&g));
  check(cudaGraphInstantiate(&r.exec,g,0ULL));check(cudaGraphDestroy(g));
  check(cudaGraphLaunch(r.exec,st));check(cudaStreamSynchronize(st));
  vector<int> got(N*145);
  check(cudaMemcpy(got.data(),out,got.size()*4,cudaMemcpyDeviceToHost));
  if(option>0)return 0;
  if(k==0)ref=got;
  if(k==1)assert(ref==got);
  if(k>1){
    vector<int> journal(41624),again(41624);
    check(r.snapshot(journal.data()));
    r.reset(flags,st);
    check(cudaGraphLaunch(r.exec,st));check(cudaStreamSynchronize(st));
    check(r.snapshot(again.data()));assert(journal==again);
    vector<int> repeated(N*145);
    check(cudaMemcpy(repeated.data(),out,repeated.size()*4,cudaMemcpyDeviceToHost));
    assert(got==repeated);
    std::ofstream file("lab/last"+std::to_string(k),std::ios::binary);
    file.write((char*)journal.data(),166496);
  }
 }
 std::mt19937 gen(317);
 for(int rep=-5;rep<41;rep++){
  std::shuffle(order.begin(),order.end(),gen);
  for(int j:order){
   auto&r=runs[j];r.reset(flags,st);
   check(cudaEventRecord(r.beg,st));
   check(cudaGraphLaunch(r.exec,st));check(cudaEventRecord(r.end,st));check(cudaEventSynchronize(r.end));
   float ms;check(cudaEventElapsedTime(&ms,r.beg,r.end));
   if(rep>=0)printf("%d,%d,%.6f\n",r.v,rep,1000*ms/N);
  }
 }
 int errors=-1;check(cudaMemcpy(&errors,stats,4,cudaMemcpyDeviceToHost));assert(!errors);
 return 0;
}
