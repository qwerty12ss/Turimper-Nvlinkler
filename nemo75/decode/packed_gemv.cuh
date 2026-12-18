#pragma once
#include "packing.cuh"
namespace compact75 {
template <int W, int K, bool activate, int lanes, int rows>
__global__ void gemv(const Word *__restrict__ w, const float *__restrict__ x, float *y,
                     int stride) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes * rows, l = threadIdx.x % lanes;
    float sum[rows][W] = {};
#pragma unroll 1
    for (int j = l * 8; j < K; j += lanes * 8) {
        Block codes[rows];
#pragma unroll
        for (int r = 0; r < rows; r++)
            codes[r].load(w, ((row + r) * K + j) / 8);
        float4 vec[W][2];
#pragma unroll
        for (int t = 0; t < W; t++) {
            vec[t][0] = *reinterpret_cast<const float4 *>(x + t * K + j);
            vec[t][1] = *reinterpret_cast<const float4 *>(x + t * K + j + 4);
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
#pragma unroll
            for (int r = 0; r < rows; r++) {
                float value = __half2float(__ushort_as_half(codes[r].at(k)));
#pragma unroll
                for (int t = 0; t < W; t++)
                    sum[r][t] = fmaf(value, reinterpret_cast<float *>(&vec[t])[k], sum[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < rows; r++) {
#pragma unroll
        for (int t = 0; t < W; t++) {
            float v = sum[r][t];
#pragma unroll
            for (int i = lanes / 2; i; i /= 2)
                v += __shfl_xor_sync(~0u, v, i, lanes);
            if (!l)
                y[t * stride + row + r] = activate ? act(v) : v;
        }
    }
}

// Additional verifier paths for W=4..6. The narrow MTP path always uses
// the same two-row kernel, even in ablations of the wider specializations.
static unsigned wide_flags = 3;
// Publish activations (1) and write remote results directly into the
// owner for O (2), shared FFN (4), QKV (8). Events still gate consumers.
static unsigned wires = 15;
template <int W, int K, bool activate = false, int lanes = 32>
static void run(int n, cudaStream_t s, const half *w, const float *x, float *y, int stride) {
    const Word *data = reinterpret_cast<const Word *>(w);
    // Wider windows reuse activations across three rows of a QKV tile
    // or four rows of the vocabulary head. The XOR reduction stays fixed.
    if constexpr (W >= 4) {
        if (wide_flags & 2) {
            if constexpr (K == 3072 && !activate) {
                if (n == 9264) {
                    constexpr int cta = W == 6 ? 64 : 128;
                    gemv<W, K, activate, lanes, 3>
                        <<<n / (3 * cta / lanes), cta, 0, s>>>(data, x, y, stride);
                    return;
                }
                if constexpr (W >= 5) {
                    if (n == 131072) {
                        gemv<W, K, activate, lanes, 4>
                            <<<n / (4 * 128 / lanes), 128, 0, s>>>(data, x, y, stride);
                        return;
                    }
                }
            }
            if constexpr (K == 1536 || (W == 4 && (K == 4096 || K == 2048 || K == 6144))) {
                constexpr int cta = K == 4096 || K == 2048 ? 64 : 256;
                if (n % (3 * cta / lanes) == 0) {
                    gemv<W, K, activate, lanes, 3>
                        <<<n / (3 * cta / lanes), cta, 0, s>>>(data, x, y, stride);
                    return;
                }
            }
        }
    }
    if (W == 2 || W == 3 || (W >= 4 && (wide_flags & 2))) {
        gemv<W, K, activate, lanes, 2><<<n / (256 / lanes), 128, 0, s>>>(data, x, y, stride);
        return;
    }
    gemv<W, K, activate, lanes, 1><<<n / (128 / lanes), 128, 0, s>>>(data, x, y, stride);
}
} // namespace compact75
namespace compact75 {
// Mask bits for QKV, O, W1, W2 and vocabulary. Bind before graph capture.
static unsigned flags;
extern "C" int compact_flags(int value) {
    flags = value;
    return 0;
}
} // namespace compact75
