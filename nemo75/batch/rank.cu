#include "candidates.cuh"
__global__ void weighted(const float4 *dots, const float4 *weights, float *score, int stride) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (j >= stride)
        return;
    const float *p = reinterpret_cast<const float *>(dots) + row * 4 * stride + j;
    float4 w = weights[row];
    score[row * stride + j] = w.x * fmaxf(0, p[0]) + w.y * fmaxf(0, p[stride]) +
                              w.z * fmaxf(0, p[2 * stride]) + w.w * fmaxf(0, p[3 * stride]);
}
extern "C" int original_select(int rows, int first, int stride, const float *scores, int *out,
                               cudaStream_t s) {
    nano_index::select<512><<<rows, 512, 0, s>>>(scores, stride, first, nullptr, out);
    return int(cudaGetLastError());
}
extern "C" int batch_select(int rows, int first, int stride, const float *scores, int *out,
                            cudaStream_t s) {
    if (stride < 4096 || stride % 4 || reinterpret_cast<size_t>(scores) % 16)
        return original_select(rows, first, stride, scores, out, s);
    if (first >= 327680)
        wide_radix::compact<32768, 8><<<rows, 512, 0, s>>>(scores, stride, first, out);
    else if (first >= 114688)
        wide_radix::compact<16384, 4><<<rows, 512, 0, s>>>(scores, stride, first, out);
    else if (first >= 32768)
        wide_radix::compact<7680, 4><<<rows, 512, 0, s>>>(scores, stride, first, out);
    else
        wide_radix::select<8, false><<<rows, 512, 0, s>>>(scores, stride, first, out);
    return int(cudaGetLastError());
}
extern "C" int batch_rank(int rows, int first, int stride, const float4 *dots,
                          const float4 *weights, float *scores, int *out, cudaStream_t s) {
    weighted<<<dim3((stride + 255) / 256, rows), 256, 0, s>>>(dots, weights, scores, stride);
    return batch_select(rows, first, stride, scores, out, s);
}
