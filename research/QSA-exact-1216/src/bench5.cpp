#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <random>
#include <string>
#include <numeric>
#include <vector>
#include <cmath>
using namespace std;
using H=uint16_t;
using U=uint32_t;
using L=uint64_t;
using S=cudaStream_t;
#define C(x) do{auto rc=cudaError_t(x);if(rc!=cudaSuccess){cerr<<__LINE__<<" "<<#x<<" "<<cudaGetErrorString(rc)<<endl;exit(4);}}while(0)
template<class T>T* alloc(size_t n){T* p;C(cudaMalloc(&p,n*sizeof(T)));return p;}
template<class T> void up(T*to,const T*from,size_t n){C(cudaMemcpy(to,from,n*sizeof(T),cudaMemcpyHostToDevice));}
template<class T> vector<T> get(T*from,size_t n){vector<T> v(n);C(cudaMemcpy(v.data(),from,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
template<class T> vector<T> readv(ifstream&in,size_t n){vector<T>v(n);in.read((char*)v.data(),n*sizeof(T));assert(in.good());return v;}
void *sym(string file,string key){auto lib=dlopen(file.c_str(),RTLD_NOW);if(!lib){cerr<<dlerror()<<endl;exit(2);}auto x=dlsym(lib,key.c_str());assert(x);return x;}
using Score=int(*)(const H*,const H*,const int*,const int*,float*,const H*,const int*,const int*,int,int,int,int,int,int,int,int,S);
using SelB=int(*)(const float*,const int*,int*,void*,int,S);
using SelS=int(*)(const float*,const int*,L*,void*,int,int,int,S);
using Pick=int(*)(const float*,const int*,void*,void*,int,int,int,S);
using Join=int(*)(L*,L*,int*,int,S);
using Fscore=int(*)(const H*,const H*,const int*,const int*,float*,const H*,const int*,const int*,int,int,int,int,int,int,int,int,S,void*);
Fscore fused;
Score oldscore,news;
SelB baseB;SelS baseS;Pick select_new,select5;Join join;
constexpr int KB=6635520,MAX=137088,WB=524416;
S st;
int *table,*both;float*z;H*bank;U*scratch;L*out;
struct D{const int64_t*in;int64_t*out;int64_t s0,s1;unsigned page;};
using Prep=int(*)(D,D,D,U*,S);
using Final=int(*)(const H*,const H*,const int*,const int*,float*,const H*,const int*,const int*,int,int,int,int,int,int,int,void*,void*,S);
Prep prepare_base,prepare_exact;
Final final_call;
D d[3];
void init_offsets(string path){
 prepare_base=(Prep)sym(path+"offsets.so","prepare24");
 prepare_exact=(Prep)sym("build/exact.so","prepare_exact");
 final_call=(Final)sym("build/exact.so","run_exact");
 int64_t ids[8]={-1,0,1,575,576,577,4294967295ll,4294967296ll};
 for(int i=0;i<3;i++){
  auto x=alloc<int64_t>(8);
  up(x,ids,8);d[i]={x,alloc<int64_t>(8),KB,128,i==0?64u:i==1?576u:2304u};
 }
 for(auto f:{prepare_base,prepare_exact}){
  C(cudaMemset(scratch,0x75,WB));
  C(f(d[0],d[1],d[2],scratch,st));C(cudaStreamSynchronize(st));
  auto a=get(scratch,4121);
  for(unsigned j=0;j<a.size();j++)assert(a[j]==(j<(f==prepare_base?32u:4120u)?0u:0x75757575u));
  for(auto&v:d){auto b=get(v.out,8);for(int j=0;j<8;j++){
    int64_t x=ids[j];assert(b[j]==(x<0?-1:(x/v.page)*v.s0+(x%v.page)*v.s1));
  }}
 }
}
int page(int p){return (p*73+17)%256;}
string root;
int limit=13;
bool sweep=false;
struct Sample{
 int k,l,N,width,nw;
 vector<int> meta;vector<H> q,tail,extra;vector<float> z0;
 H *K,*dq,*dt;int *m;
 void init(int ctx,int layer){
  k=ctx;l=layer;
  ifstream f(root+"/k"+to_string(k)+"-"+to_string(l)+".bin",ios::binary);
  auto hd=readv<int>(f,4);assert(hd[0]==k&&hd[1]==l);nw=hd[2];N=hd[3];
  auto h=readv<H>(f,N*128);z0=readv<float>(f,8*N);
  meta=readv<int>(f,nw*144);q=readv<H>(f,nw*4096);tail=readv<H>(f,nw*1024);extra=readv<H>(f,nw*80*128);
  width=meta[3];assert(width<=MAX&&N==k*256&&nw<64);
  K=bank+layer*576*128;dq=alloc<H>(4096);dt=alloc<H>(1024);m=alloc<int>(144);
  for(int p=0;p*576<N;p++)up(K+size_t(page(p))*KB,h.data()+p*576*128,min(576,N-p*576)*128);
 }
 void resize_history(int ctx){
  const int from=N, to=ctx*256;
  assert(to>=16384&&to+64<=MAX);
  width=ctx<256?MAX:MAX/2;
  for(int j=0;j<nw;j++){
   int* md=meta.data()+144*j;
   md[0]+=(to-from)*4;md[3]=width;
   for(int r=0;r<8;r++)md[8+r]+=to-from;
  }
  if(to!=from){
   ifstream f(root+"/k"+to_string(k)+"-"+to_string(l)+".bin",ios::binary);
   f.seekg(16);auto h=readv<H>(f,from*128);
   if(to>from)for(int a=from;a<to;){
    int len=min(to-a,576-a%576);
    up(K+size_t(page(a/576))*KB+(a%576)*128,h.data()+(a-from)*128,len*128);a+=len;
   }
   for(int i=0;i<nw;i++)copy_n(h.data()+(to-16)%from*128,16*128,extra.data()+i*80*128);
   vector<float> v(8*to);
   for(int a=0;a<8;a++)for(int j=0;j<to;j++)v[a*to+j]=z0[a*from+j%from];
   z0.swap(v);
  }
  k=ctx;N=to;
 }
 void set(int i){
  up(dq,q.data()+4096*i,4096);up(dt,tail.data()+1024*i,1024);up(m,meta.data()+144*i,144);
  for(int a=N-16;a<N+64;){
   int len=min(N+64-a,576-a%576);
   up(K+size_t(page(a/576))*KB+(a%576)*128,extra.data()+i*80*128+(a-N+16)*128,len*128);a+=len;
  }
 }
 ~Sample(){C(cudaFree(dq));C(cudaFree(dt));C(cudaFree(m));}
 void run(int rank,int mode){
  // -3 H12 score, -2 H19 score, -1 H19 plus original selection, -4 H12 plus original.
  C((mode==11?prepare_exact:prepare_base)(d[0],d[1],d[2],scratch,st));
  if(mode==12){
   C(news(dq,K,table,m+8,z,dt,m,m+16,width,512,128,KB,576,rank,0,2,st));
   C(select5(z,m+8,out,scratch,width,rank,12,st));return;
  }
  if(mode==11||mode==8){
   C(final_call(dq,K,table,m+8,z,dt,m,m+16,width,512,128,KB,576,rank,mode==11,out,scratch,st));
   return;
  }
  bool h12=mode==-4||mode==-3;
  if(mode>=6)C(fused(dq,K,table,m+8,z,dt,m,m+16,width,512,128,KB,576,rank,0,mode,st,scratch));
  else C((h12?oldscore:news)(dq,K,table,m+8,z,dt,m,m+16,width,512,128,576*128*90,576,rank,0,h12?19:2,st));
  if(mode==-3||mode==-2)return;
  if(mode<0){

   if(rank<0)C(baseB(z,m+8,(int*)out,scratch,width,st));
   else C(baseS(z,m+8,out,scratch,width,rank,576,st));
  }else C(select_new(z,m+8,out,scratch,width,rank,mode,st));
 }
};
void guard(){
 auto a=get(scratch+WB/4,128),b=get((U*)(out+4096),128);
 for(auto u:a)assert(u==0x75757575);
 for(auto u:b)assert(u==0x75757575);
}
vector<L> norm(int rank){
 auto a=get(out,rank<0?2048:4096);
 if(rank>=0)for(int r=0;r<8;r++)sort(a.begin()+r*512,a.begin()+r*512+512);
 return a;
}
void compare(const vector<L>&a,const vector<L>&b,int k,int l,int i,int rank,int mode){
 if(a!=b){
  int j=mismatch(a.begin(),a.end(),b.begin()).first-a.begin();
  cerr<<"mismatch "<<k<<" "<<l<<" "<<i<<" "<<rank<<" "<<mode<<" "<<j<<" "<<hex<<a[j]<<" "<<b[j]<<dec<<endl;exit(5);
 }
}
void test_set(Sample&x,int r,ofstream&check){
 int wc=sweep?1:x.nw;
 int first=0;
 for(int i=0;i<wc;i++){
  x.set(i);C(cudaMemset(z,0,8*MAX*4)); x.run(r,-4);C(cudaStreamSynchronize(st));
  auto ref=norm(r); auto gold=get(z,x.width*8);
  if(!i)for(int a=0;a<8;a++)for(int j=0;j<x.N;j++)if(r<0||j/576%2==r){
    int u=r<0?j:j/1152*576+j%576;assert(!memcmp(&x.z0[a*x.N+j],&gold[a*x.width+u],4));first++;
  }
  for(int mode=-1;mode<limit;mode++){
   if(mode!=-1&&mode!=12&&mode!=11)continue;
   C(cudaMemset(z,0,8*MAX*4)); C(cudaMemset(out,0xa5,4096*8));x.run(r,mode);C(cudaStreamSynchronize(st));
   auto cand=norm(r);compare(ref,cand,x.k,x.l,i,r,mode);
   if(mode<=0||i==0||mode>=6){auto cur=get(z,x.width*8);assert(!memcmp(gold.data(),cur.data(),gold.size()*4));}
   guard();
  }
 }
 check<<x.k<<','<<4*x.l+3<<','<<r<<','<<wc<<','<<first<<','<<wc*8*512<<",0,0"<<endl;
}
void edge(){
 // Ties at all indices and pathological outliers in a single bin, independent CPU answer.
 int *v=alloc<int>(8);
 for(int r:{-1,0,1})for(int kind=0;kind<6;kind++){
  int width=r<0?MAX:MAX/2;
  int vis[]={16384,16385,17133,65535,65536,65538,131073,137080};
  if(kind==5){int small[]={0,1,255,512,513,1000,2048,4095};copy(small,small+8,vis);}
  up(v,vis,8);
  vector<float>a(8*width);vector<L> gold(r<0?2048:4096);
  for(int row=0;row<8;row++){
   int u=vis[row],n=r<0?u:u/1152*576+min(576,max(0,u%1152-r*576));
   vector<L>keys(n);for(int i=0;i<n;i++){
    int id=r<0?i:(i/576*2+r)*576+i%576;
    float f=kind==0?0:kind==1?77.f:kind==2?1000.f+(i%639)*.03f:kind==3?63.f+(i%197)*.0001f:float((i*37+row)%541);
    a[row*width+i]=f;U b;memcpy(&b,&f,4);keys[i]=(L(b)<<32)|(0xffffffffu-id);
   }
   sort(keys.rbegin(),keys.rend());keys.resize(512,0);
   if(r<0){
    vector<int> ids;for(int j=0;j<min(n,512);j++)ids.push_back(~U(keys[j]));
    sort(ids.begin(),ids.end());ids.resize(512,-1);memcpy((int*)gold.data()+512*row,ids.data(),2048);
   }else{sort(keys.begin(),keys.end());copy(keys.begin(),keys.end(),gold.begin()+row*512);}
  }
  up(z,a.data(),a.size());
  for(int m:{0,12,11}){
   if(m>=8){
    vector<U> hist(4120);
    for(int row=0;row<8;row++){
     int u=vis[row],n=r<0?u:u/1152*576+min(576,max(0,u%1152-r*576));
     for(int i=0;i<n;i++)hist[row*515+min(511,int(a[row*width+i]*4))]++;
    }
    up(scratch,hist.data(),hist.size());
   }
   C((m==12?select5:select_new)(z,v,out,scratch,width,r,m,st));C(cudaStreamSynchronize(st));guard();compare(gold,norm(r),0,0,kind,r,m);
  }
 }
 C(cudaFree(v));cout<<"edge OK"<<endl;
}
void verify_join(Sample& x,ofstream& info){
 auto a=alloc<L>(4096);auto ids=alloc<int>(4096);
 for(int i=0;i<x.nw;i++){
  x.set(i);vector<int> ref;
  for(int mode:{-1,12,11}){
   x.run(0,mode);C(cudaMemcpyAsync(a,out,4096*8,cudaMemcpyDeviceToDevice,st));x.run(1,mode);
   for(int rev=0;rev<2;rev++){
    C(join(rev?out:a,rev?a:out,ids,1,st));C(cudaStreamSynchronize(st));auto v=get(ids,4096);
    if(ref.empty())ref=v;
    assert(v==ref);
   }
  }
 }
 info<<x.k<<','<<4*x.l+3<<','<<x.nw<<','<<x.nw*4096<<",0"<<endl;
 C(cudaFree(a));C(cudaFree(ids));
}
void measure(Sample*x,int r,ofstream&outf,int gpu,int slot){
 vector<cudaGraphExec_t> graphs(limit+4,nullptr);
 vector<int> modes;
 for(int mode=-4;mode<limit;mode++)if(mode==-4||mode==-1||mode==12||mode==11)modes.push_back(mode);
 int k=x[0].k;
 for(int l=0;l<10;l++)x[l].set(slot);
 for(int m:modes){
   for(int l=0;l<10;l++)x[l].run(r,m);
   C(cudaStreamSynchronize(st));
   cudaGraph_t g;cudaGraphExec_t exe;
   C(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
   for(int l=0;l<10;l++)x[l].run(r,m);
   C(cudaStreamEndCapture(st,&g));C(cudaGraphInstantiate(&exe,g,0));C(cudaGraphDestroy(g));graphs[m+4]=exe;
 }
 mt19937 gen(2175+slot);cudaEvent_t a,b;C(cudaEventCreate(&a));C(cudaEventCreate(&b));
 for(int it=-3;it<19;it++){
  shuffle(modes.begin(),modes.end(),gen);
  for(int m:modes){
   C(cudaEventRecord(a,st));for(int j=0;j<4;j++)C(cudaGraphLaunch(graphs[m+4],st));C(cudaEventRecord(b,st));C(cudaEventSynchronize(b));float ms;
   C(cudaEventElapsedTime(&ms,a,b));if(it>=0)outf<<gpu<<','<<k<<','<<r<<','<<slot<<','<<m<<','<<it<<','<<ms*250<<'\n';
  }
 }
 outf.flush();guard();C(cudaEventDestroy(a));C(cudaEventDestroy(b));for(auto g:graphs)if(g)C(cudaGraphExecDestroy(g));
}
int main(int argc,char**argv){
 assert(argc>=3);int gpu=atoi(getenv("TEST_GPU"));int n;C(cudaGetDeviceCount(&n));assert(n==1);char buf[32];C(cudaDeviceGetPCIBusId(buf,32,0));assert(string(buf)==(gpu?"0000:82:00.0":"0000:05:00.0"));
 ifstream tmp("root");tmp>>root;assert(root.find("/dev/shm/qexact.")==0);
 string path="../qwen4-35b-sm75-tp2-20261204/performance/tp2-qexact-1216/";
 oldscore=(Score)sym(path+"qsa12.so","run12");news=(Score)sym(path+"qsa19.so","run12");
 baseB=(SelB)sym(path+"ready.so","ready75");baseS=(SelS)sym(path+"shard.so","selectShard");
 fused=(Fscore)sym("build/exact.so","fused");select_new=(Pick)sym("build/exact.so","select_exact");join=(Join)sym(path+"libqsa10.so","merge10");
 C(cudaStreamCreate(&st));table=alloc<int>(256);vector<int>ht(256);for(int i=0;i<256;i++)ht[i]=page(i);up(table,ht.data(),256);
 bank=alloc<H>(256ull*KB);z=alloc<float>(size_t(MAX)*8);out=alloc<L>(4096+64);scratch=alloc<U>(WB/4+128);
 C(cudaMemset(out+4096,0x75,512));C(cudaMemset(scratch+WB/4,0x75,512));
 init_offsets(path);select5=(Pick)sym("build/b5.so","select5");
 ofstream check(string(argv[1])+"-check.csv"),outf(string(argv[1])+".csv");
 check<<"k,layer,rank,windows,first,pairs,score_diff,top_diff\n";outf<<"gpu,k,rank,slot,mode,it,us\n";
 ofstream ji(string(argv[1])+"-join.csv");ji<<"k,layer,windows,pairs,diff\n";edge();
 sweep=string(argv[1]).find("data/sweep")==0;
 for(int i=2;i<argc;i++){
  int k=atoi(argv[i]);assert((sweep&&k>=64&&k<=533)||k==64||k==128||k==256||k==512);
  if(sweep){
   Sample x[10];for(int l=0;l<10;l++){x[l].init(k<=128?128:k<=256?256:512,l);x[l].resize_history(k);}
   for(int r=k<256?-1:0;r<(k<256?0:2);r++){
    for(auto&v:x)test_set(v,r,check);
    for(int slot:{0,x[0].nw-1})measure(x,r,outf,gpu,slot);
    cout<<"sweep "<<k<<" "<<r<<endl;
   }
   continue;
  }
  Sample x[10];for(int l=0;l<10;l++)x[l].init(k,l);
  if(k>128)for(auto&v:x)verify_join(v,ji);
  for(int r=k<=128?-1:0;r<(k<=128?0:2);r++){
   for(auto&v:x)test_set(v,r,check);
   cout<<k<<" "<<r<<" exact OK"<<endl;
   for(int slot:{0,x[0].nw/2,x[0].nw-1})measure(x,r,outf,gpu,slot);
  }
 }
 return 0;
}
