#define main standard_bench
#include "bench-b2.cpp"
#undef main
using Plane=int(*)(int,const H*,const U*,const U*,const U*,const H*,const float*,const float*,float*,U*,int,int,int,S);
Plane call;
template<class T> T* load(ifstream&f,size_t n){auto v=readv<T>(f,n);auto p=alloc<T>(n);up(p,v.data(),n);return p;}
struct Part{
 U*mid,*tail; H*rad;float*nq,*lo;vector<U>mask;
 void init(ifstream&f,int n,int h){
  mid=load<U>(f,n*(h-8)*4);tail=load<U>(f,n*(16-h)*4);
  rad=load<H>(f,n);nq=load<float>(f,32);lo=load<float>(f,8);mask=readv<U>(f,n/16);
 }
 ~Part(){C(cudaFree(mid));C(cudaFree(tail));C(cudaFree(rad));C(cudaFree(nq));C(cudaFree(lo));}
};
struct Packed: Sample{
 Part a[2];U*hi,*flags;int n,rank;
 void init(int ctx,int layer){
  Sample::init(ctx,layer);set(0);rank=k>128?0:-1;
  n=rank<0?N:N/1152*576+min(576,N%1152);assert(n%16==0);
  ifstream f(root+"/k"+to_string(k)+"-"+to_string(l)+".planes",ios::binary);
  hi=load<U>(f,n*32);flags=alloc<U>(n/16);
  for(int j=0;j<2;j++)a[j].init(f,n,11+j);
  assert(f.peek()==EOF);
  int vis[8];fill(vis,vis+8,N);up(m+8,vis,8);
 }
 ~Packed(){C(cudaFree(hi));C(cudaFree(flags));}
 void calc(int h,int force){
  if(!h){run(rank,-2);return;}
  auto&p=a[h-11];C(call(h,dq,hi,p.mid,p.tail,p.rad,p.nq,p.lo,z,flags,width,n/16,force,st));
 }
 vector<L> sortres(){
  C(cudaMemsetAsync(scratch,0,128,st));
  if(rank<0)C(baseB(z,m+8,(int*)out,scratch,width,st));
  else C(baseS(z,m+8,out,scratch,width,rank,576,st));
  C(cudaStreamSynchronize(st));return norm(rank);
 }
 void test(ofstream&log){
  calc(0,0);auto ref=sortres();auto gold=get(z,width*8);
  for(int h:{11,12})for(int force:{1,0}){
   calc(h,force);auto cur=sortres();auto cand=get(z,width*8);auto mask=get(flags,n/16);
   int mismatch=0,miss=0,df=0;
   for(int i=0;i<n/16;i++)df+=mask[i]!=a[h-11].mask[i];
   for(int r=0;r<8;r++){
    vector<float>b(gold.begin()+r*width,gold.begin()+r*width+n);
    nth_element(b.begin(),b.end()-512,b.end());float theta=b[n-512];
    for(int i=0;i<n;i++){
     int j=width*r+i;
     if(mask[i/16])mismatch+=memcmp(&cand[j],&gold[j],4)!=0;
     else miss+=gold[j]>=theta;
    }
   }
   log<<k<<','<<4*l+3<<','<<h<<','<<force<<','<<n/16<<','<<accumulate(mask.begin(),mask.end(),0)<<','<<df<<','<<mismatch<<','<<miss<<','<<(cur!=ref)<<endl;
   assert(!mismatch&&!miss&&cur==ref);
  }
 }
};
void measureP(Packed*x,ofstream&log,int gpu){
 vector<cudaGraphExec_t> gs;
 for(int h:{0,11,12})for(int f:{-1,0,1}){
  if(!h&&f!=-1)continue;
  cudaGraph_t g;cudaGraphExec_t e;
  C(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
  for(int l=0;l<10;l++)x[l].calc(h,f);
  C(cudaStreamEndCapture(st,&g));C(cudaGraphInstantiate(&e,g,0));C(cudaGraphDestroy(g));gs.push_back(e);
 }
 mt19937 gen(122);cudaEvent_t a,b;C(cudaEventCreate(&a));C(cudaEventCreate(&b));vector<int> order{0,1,2,3,4,5,6};
 for(int it=-3;it<25;it++){
  shuffle(order.begin(),order.end(),gen);
  for(int m:order){
   C(cudaEventRecord(a,st));for(int j=0;j<4;j++)C(cudaGraphLaunch(gs[m],st));C(cudaEventRecord(b,st));C(cudaEventSynchronize(b));float ms;
   C(cudaEventElapsedTime(&ms,a,b));if(it>=0)log<<gpu<<','<<x[0].k<<','<<(m?11+(m-1)/3:0)<<','<<(m?(m-1)%3-1:0)<<','<<it<<','<<250*ms<<'\n';
  }
 }
 log.flush();C(cudaEventDestroy(a));C(cudaEventDestroy(b));for(auto g:gs)C(cudaGraphExecDestroy(g));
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
 call=(Plane)sym("build/planes.so","planes");
 ofstream check(string(argv[1])+"-check.csv"),outf(string(argv[1])+".csv");
 check<<"k,layer,h,force,warps,keep,cpu_diff,score_diff,miss,top_diff\n";outf<<"gpu,k,h,force,it,us\n";
 for(int i=2;i<argc;i++){
  int k=atoi(argv[i]);assert(k==64||k==128||k==256||k==512);
  Packed x[10];for(int l=0;l<10;l++){x[l].init(k,l);x[l].test(check);}
  cout<<k<<" OK"<<endl;measureP(x,outf,gpu);
 }
}
