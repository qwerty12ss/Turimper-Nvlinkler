#include "rt.h"
#include "masked16.h"
#include <numeric>
#include <cstring>
using Fn=int(*)(const half*,const half*,const int*,const int*,float*,const half*,const int*,const int*,int,int,int,int,int,int,int,int,S);
template<typename T> vector<T> readv(ifstream& f,int n){
 vector<T> a(n);f.read((char*)a.data(),n*sizeof(T));assert(f.good());return a;
}
template<class T> T* upload(const vector<T>& a){return alloc(a.size(),a.data());}
__global__ void screen(const half* q,const signed char* x,const half2* radii,const float* norm,const float* lo,U* mask){
 unsigned w=threadIdx.x/32,l=threadIdx.x%32,g=blockIdx.x*4+w;
 __shared__ __align__(32) half qs[32*136];
 __shared__ __align__(32) half storage[16*136*4];
 half* buf=storage+16*136*w;
 for(int u=threadIdx.x;u<32*16;u+=128)
  *reinterpret_cast<uint4*>(qs+(u/16)*136+8*(u%16))=*reinterpret_cast<const uint4*>(q+8*u);
 #pragma unroll
 for(int i=0;i<8;i++){
   unsigned u=l+i*32,j=g*16+u/16;
   half s=__low2half(radii[j]);
   uint2 r=*reinterpret_cast<const uint2*>(x+128*j+8*(u%16));
   uint4 v;
   #pragma unroll
   for(int a=0;a<8;a++)reinterpret_cast<half*>(&v)[a]=__hmul(s,__int2half_rn(int(reinterpret_cast<signed char*>(&r)[a])));
   *reinterpret_cast<uint4*>(buf+(u/16)*136+(u%16)*8)=v;
 }
 __syncthreads();
 wm::fragment<wm::accumulator,16,16,16,float> acc[2];
 wm::fill_fragment(acc[0],0.f);
 wm::fill_fragment(acc[1],0.f);
 #pragma unroll
 for(int i=0;i<128;i+=16){
    wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> v;
    wm::load_matrix_sync(v,buf+i,136);
    #pragma unroll
    for(int j=0;j<2;j++){
        wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b;
        wm::load_matrix_sync(b,qs+j*16*136+i,136);
        wm::mma_sync(acc[j],v,b,acc[j]);
    }
 }
 const int row=(l/4)+(l%2)*8;
 float r=__half2float(__high2half(radii[16*g+row]));
 bool pass=false;
 #pragma unroll
 for(int col=0;col<4;col++){
     int idx=4*(col%2),t=col*2+(l%4)/2;
     auto &a=acc[col/2];
     float aa=a.x[idx+(l%2)*2],bb=a.x[idx+(l%2)*2+1];
     float cc=__shfl_xor_sync(0xffffffff,a.x[idx+(1-l%2)*2],1);
     float dd=__shfl_xor_sync(0xffffffff,a.x[idx+(1-l%2)*2+1],1);
     int h=(l%2)*2;
     float v=fmaxf(0,aa+r*norm[4*t+h])+fmaxf(0,bb+r*norm[4*t+h+1])+fmaxf(0,cc+r*norm[4*t+2-h])+fmaxf(0,dd+r*norm[4*t+3-h]);
     pass|=v+.002f>=lo[t];
 }
 bool keep=__any_sync(0xffffffff,pass);if(!l)mask[g]=keep;
}
int main(int argc,char**argv){
 assert(argc==2);int count;C(cudaGetDeviceCount(&count));assert(count==1);char bus[32];C(cudaDeviceGetPCIBusId(bus,32,0));assert(string(bus)=="0000:05:00.0");
 S st;C(cudaStreamCreate(&st));cudaEvent_t start,stop;C(cudaEventCreate(&start));C(cudaEventCreate(&stop));
 string path="../qwen4-35b-sm75-tp2-20261204/performance/tp2-rtreal-1216/";
 auto load=[&](string name){auto lib=dlopen((path+name+".so").c_str(),RTLD_NOW);assert(lib);auto f=(Fn)dlsym(lib,"run12");assert(f);return f;};
 auto ref=load("qsa12"),late=load("qsa19");
 ifstream file("root");string root;file>>root;
 ofstream out(string(argv[1])+".csv"),bits(string(argv[1])+"-check.csv");
 out<<"k,layer,B16,round,kind,us\n";
 bits<<"k,layer,B16,keep,mask_diff,score_diff,miss\n";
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
  ifstream inp(root+"/"+to_string(k)+"-"+to_string(l)+".q8",ios::binary);
  auto x=upload(readv<signed char>(inp,64*B*128));auto rad=upload(readv<half2>(inp,64*B));
  auto norm=upload(readv<float>(inp,32)),lo=upload(readv<float>(inp,8));
  auto expected=readv<U>(inp,4*B);
  auto mask=alloc<U>(4*B);
  auto run=[&](int i){
   if(i==0)original(ref,19);
   if(i==1)original(late,2);
   if(i==2||i==4)screen<<<B,128,0,st>>>(q,x,rad,norm,lo,mask);
   if(i==3||i==4)masked(mask);
  };
  C(cudaMemsetAsync(z,0,width*8*4,st));run(4);C(cudaStreamSynchronize(st));
  auto scores=get(z,width*8);auto flags=get(mask,B*4);
  int bad=0,miss=0,diff=0;
  for(int u=0;u<B*4;u++)diff+=flags[u]!=expected[u];
  for(int row=0;row<8;row++)for(int h=0;h<width;h++){
    int idx=width*row+h;
    bool dropped=h<B*64&&!flags[h/16];
    miss+=dropped&&truth[idx]>=tau[row];
    float v=dropped?0:truth[idx];bad+=memcmp(&v,&scores[idx],sizeof(float))!=0;
  }
  bits<<k<<','<<4*l+3<<','<<4*B<<','<<accumulate(flags.begin(),flags.end(),0)<<','<<diff<<','<<bad<<','<<miss<<endl;
  assert(!bad&&!miss);
  vector<int> order{0,1,2,3,4};
  vector<string> names={"qsa12","qsa19","screen","masked","both"};
  for(int it=-3;it<21;it++){
   shuffle(order.begin(),order.end(),gen);
   for(int j:order){
    int reps=12;C(cudaEventRecord(start,st));
    for(int ct=0;ct<reps;ct++)run(j);
    C(cudaEventRecord(stop,st));C(cudaEventSynchronize(stop));float ms;C(cudaEventElapsedTime(&ms,start,stop));
    if(it>=0)out<<k<<','<<4*l+3<<','<<4*B<<','<<it<<','<<names[j]<<','<<ms*1000/reps<<'\n';
   }
  }
  out.flush();cout<<k<<" layer "<<4*l+3<<endl;
  for(void* d:vector<void*>{q,K,tail,oracle,meta,x,rad,norm,lo,mask})C(cudaFree(d));
 }
}
