// H18 restores only the validated parameter prefix. No token IDs, paths or prompts.
#include <stddef.h>
static_assert(offsetof(Online17,acc)==16*sizeof(float));
static_assert(offsetof(Online17,X)==32*sizeof(float));
extern "C" int load18(const float *host,cudaStream_t stream){
    void *state=nullptr;
    auto e=cudaGetSymbolAddress(&state,a17);
    if(e!=cudaSuccess)return e;
    return cudaMemcpyAsync(state,host,32*sizeof(float),cudaMemcpyHostToDevice,stream);
}
