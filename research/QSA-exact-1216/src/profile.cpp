#define main bench_main
#include "bench.cpp"
#undef main
extern "C" cudaError_t cudaProfilerStart();
extern "C" cudaError_t cudaProfilerStop();
// No model, network, GPU other than the one identified by CUDA_VISIBLE_DEVICES and PCI bus.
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
 init_offsets(path);
 for(int i=2;i<argc;i++){
  int k=atoi(argv[i]),rank=k<=128?-1:0;assert(k==64||k==128||k==256||k==512);
  Sample x;x.init(k,5);x.set(0);
  x.run(rank,-1);C(cudaStreamSynchronize(st));auto a=norm(rank);
  x.run(rank,11);C(cudaStreamSynchronize(st));assert(a==norm(rank));
  C(cudaProfilerStart());
  x.run(rank,-1);x.run(rank,11);C(cudaStreamSynchronize(st));
  C(cudaProfilerStop());guard();
 }
}
