// Score four DSA heads and reduce immediately. No [queries,4,history] buffer.
#include <cuda_fp16.h>
#include "select.cuh"
namespace idx75 {
__device__ __forceinline__ void product(float *d, unsigned a, unsigned b, unsigned c) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a), "r"(b), "r"(c));
}
template <int M, int N>
__global__ void score(int rows, int first, int stride, const half *q, const half *keys,
                      const float *w, float *out) {
    constexpr int NR = N / 2;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int g = lane / 4, s = lane % 4;
    int start = blockIdx.x * M * 4 + M * warp;
    int row = blockIdx.y * N;
    if (start >= min(stride, first + row + N))
        return;
    float sum[M / 16][NR][4] = {};
#pragma unroll
    for (int k = 0; k < 128; k += 32) {
        uint4 a[M / 8], b[NR];
#pragma unroll
        for (int i = 0; i < M / 8; i++) {
            int r = min(start + i * 8 + g, stride - 1);
            a[i] = *reinterpret_cast<const uint4 *>(keys + r * 128 + k + 8 * s);
        }
#pragma unroll
        for (int j = 0; j < NR; j++) {
            int r = min(row + j * 2 + g / 4, rows - 1);
            b[j] = *reinterpret_cast<const uint4 *>(q + (4 * r + g % 4) * 128 + k + 8 * s);
        }
#pragma unroll
        for (int x = 0; x < 4; x++)
#pragma unroll
            for (int i = 0; i < M / 16; i++)
#pragma unroll
                for (int j = 0; j < NR; j++)
                    product(sum[i][j], reinterpret_cast<unsigned *>(&a[2 * i])[x],
                            reinterpret_cast<unsigned *>(&a[2 * i + 1])[x],
                            reinterpret_cast<unsigned *>(&b[j])[x]);
    }
#pragma unroll
    for (int j = 0; j < NR; j++) {
        int r = row + 2 * j + s / 2;
        float2 beta = reinterpret_cast<const float2 *>(w)[2 * min(r, rows - 1) + (s % 2)];
#pragma unroll
        for (int i = 0; i < M / 8; i++) {
            float *p = sum[i / 2][j] + 2 * (i % 2);
            float u = fmaxf(p[0], 0.f) * beta.x + fmaxf(p[1], 0.f) * beta.y;
            u += __shfl_xor_sync(~0u, u, 1);
            int t = start + i * 8 + g;
            if (!(s & 1) && r < rows && t < stride)
                out[r * stride + t] = u;
        }
    }
}
} // namespace idx75
extern "C" int batch_score(int mode, int rows, int first, int stride, const half *q, const half *k,
                           const float *w, float *scores, cudaStream_t s) {
#define GO(M, N)                                                                                   \
    idx75::score<M, N><<<dim3((stride + 4 * M - 1) / (4 * M), (rows + N - 1) / N), 128, 0, s>>>(   \
        rows, first, stride, q, k, w, scores)
    switch (mode) {
    case 0:
        GO(32, 8);
        break;
    case 1:
        GO(64, 8);
        break;
    case 2:
        GO(32, 16);
        break;
    case 4:
        GO(16, 32);
        break;
    case 3:
        GO(64, 16);
        break;
    default:
        return -1;
    }
    return int(cudaGetLastError());
}
