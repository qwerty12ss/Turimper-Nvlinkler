#pragma once
namespace verify75 {
template <int W, int K, bool activate = false, bool transpose = false, int LANES = 32>
__device__ __forceinline__ void rows(const half *__restrict__ a, const float *__restrict__ x,
                                     float *y, int ys, int r) {
    int l = threadIdx.x % LANES;
    float s[W] = {};
#pragma unroll 1
    for (int j = l * 8; j < K; j += 8 * LANES) {
        uint4 w = *reinterpret_cast<const uint4 *>(a + r * K + j);
        const half2 *h = reinterpret_cast<const half2 *>(&w);
        float4 vec[W][2];
#pragma unroll
        for (int t = 0; t < W; t++) {
            vec[t][0] = *reinterpret_cast<const float4 *>(x + t * K + j);
            vec[t][1] = *reinterpret_cast<const float4 *>(x + t * K + j + 4);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 f = __half22float2(h[i]);
#pragma unroll
            for (int t = 0; t < W; t++) {
                float *z = reinterpret_cast<float *>(&vec[t]);
                s[t] = fmaf(f.x, z[2 * i], s[t]);
                s[t] = fmaf(f.y, z[2 * i + 1], s[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < W; t++) {
        float v = s[t];
#pragma unroll
        for (int i = LANES / 2; i; i /= 2)
            v += __shfl_xor_sync(~0u, v, i, LANES);
        if (!l)
            y[t * ys + (transpose ? (r % 32) * (L / 32) + r / 32 : r)] = activate ? act(v) : v;
    }
}
template <int W, int K, bool activate = false, bool transpose = false>
__global__ void matw(const half *__restrict__ a, const float *__restrict__ x, float *y, int ys) {
    rows<W, K, activate, transpose>(a, x, y, ys, blockIdx.x * 4 + threadIdx.x / 32);
}
} // namespace verify75
