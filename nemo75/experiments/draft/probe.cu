#include "../../decode/draft.cu"
// Only for measurements with the full draft vocabulary. The target is unmodified.
extern "C" const char* probe(float* scores){
    try{
        if(mtp::mode!=0)throw std::runtime_error("full vocabulary required");
        CK(cudaSetDevice(1));
        CK(cudaMemcpyPeer(scores,1,mtp::p[0]->scores,0,sizeof(float)*V/2));
        CK(cudaMemcpy(scores+V/2,mtp::p[1]->scores,sizeof(float)*V/2,cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(0));
    }GUARD;
}
