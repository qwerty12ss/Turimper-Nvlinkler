#include "mqa.cuh"
using namespace nano_attention;
extern "C" int batch_attention(int rows, int pos, int stride, const half *q, const half *kv,
                               const int *ids, half *out, cudaStream_t s) {
    Args a = {q, kv, ids, pos, stride, out, nullptr, nullptr, nullptr, nullptr};
    attend<<<rows, 128, 0, s>>>(a);
    return int(cudaGetLastError());
}
