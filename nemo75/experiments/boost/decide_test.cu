#include "../../batch/select.cuh"
constexpr int WMAX=6,V=262144,D=3072;
#include "decide.cuh"
extern "C" int check_pick(int rows,const float* logits,const int* guesses,float* scratch,int* mapped,cudaStream_t stream){
    auto error=cudaHostGetDevicePointer((void**)&pick75::cpu_ids,mapped,0);
    if(error!=cudaSuccess)return int(error);
    pick75::run(rows,logits,guesses,scratch,stream);
    return int(cudaGetLastError());
}
