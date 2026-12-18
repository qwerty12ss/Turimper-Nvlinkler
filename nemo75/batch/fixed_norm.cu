#include <cuda_runtime.h>
namespace draft_input {
constexpr int D = 3072;
__device__ float sum(float v) {
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__global__ void norm(const float *x, const float *w, float *out) {
    __shared__ float partial[16];
    int i = threadIdx.x;
    x += blockIdx.x * D;
    out += blockIdx.x * D;
    float s = 0, v[6];
#pragma unroll
    for (int j = 0; j < 6; j++) {
        float value = x[i + 512 * j];
        v[j] = value;
        s += value * value;
    }
    s = sum(s);
    if (!(i % 32))
        partial[i / 32] = s;
    __syncthreads();
    s = sum((i % 32) < 16 ? partial[i % 32] : 0.f);
    float inv = rsqrtf(s / D + 1e-5f);
#pragma unroll
    for (int j = 0; j < 6; j++)
        out[i + 512 * j] = v[j] * inv * w[i + 512 * j];
}
extern "C" int norm_rows(int n, const float *z, const float *scale, float *out,
                         cudaStream_t stream) {
    norm<<<n, 512, 0, stream>>>(z, scale, out);
    return int(cudaGetLastError());
}
} // namespace draft_input
