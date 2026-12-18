#include "parallel.cuh"
extern "C" int batch_parallel(int rows, int stride, const float *scores, const int *pos, int *out,
                              parallel_select::Scratch *tmp, cudaStream_t s) {
    parallel_select::run(rows, stride, scores, pos, out, tmp, s);
    return int(cudaGetLastError());
}
extern "C" int batch_parallel_bytes() { return sizeof(parallel_select::Scratch); }
