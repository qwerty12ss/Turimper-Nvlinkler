// SM75 MQA, 16 heads share the same 256-dimensional K and V.
// Split-D construction adapted from mixed75/h/h12/cuda/coop/main/coop.cu.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace nano_attention {
constexpr int KEEP = 2048;
using U32 = unsigned;
__device__ __forceinline__ void mma(float *d, U32 a, U32 b, U32 c) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a), "r"(b), "r"(c));
}
__device__ U32 two(const half *p) { return *reinterpret_cast<const U32 *>(p); }
struct alignas(128) Tile {
    half k[16][264], v[16][264];
    float dot[4][16][17], maximum[16], den[16], old[16];
    half prob[16][16];
};
struct Pack {
    uint4 k[4], v[4];
};
__device__ __forceinline__ Pack load(const half *kv, const int *ids, int start, int end) {
    int lane = threadIdx.x & 31;
    Pack p;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int r = min(start + j * 4 + int(threadIdx.x / 32), end - 1);
        int idx = ids ? ids[r] : r;
        const uint4 *base = reinterpret_cast<const uint4 *>(kv + idx * 512);
        p.k[j] = base[lane];
        p.v[j] = base[lane + 32];
    }
    return p;
}
struct Args {
    const half *q, *kv;
    const int *ids;
    int pos, stride;
    half *out;
    float *partial, *lse;
    const int *devpos;
    half *const *table;
};
__global__ void __launch_bounds__(128, 2) attend(Args a) {
    __shared__ Tile tile;
    const int row = blockIdx.x, split = blockIdx.y, t = threadIdx.x, w = t / 32, l = t % 32,
              g = l / 4, s = l % 4;
    int len = (a.devpos ? *a.devpos : a.pos) + row + 1;
    const half *kv = a.table ? a.table[0] : a.kv;
    int count = min(KEEP, len);
    int span = ((count + int(gridDim.y) - 1) / int(gridDim.y) + 15) & ~15;
    int first = split * span, end = min(first + span, count);
    int off = (row * gridDim.y + split) * 16;
    if (first >= end) {
        if (t < 16)
            a.lse[off + t] = -INFINITY;
        return;
    }
    const int *ids = len > KEEP ? a.ids + row * KEEP : nullptr;
    Pack next = load(kv, ids, first, end);
    U32 qr[2][8];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int d = 0; d < 8; d++)
            qr[i][d] = two(a.q + row * a.stride + (g + 8 * i) * 256 + w * 64 + d * 8 + 2 * s);
    if (t < 16) {
        tile.maximum[t] = -INFINITY;
        tile.den[t] = 0;
    }
    float acc[2][4][4] = {};
    for (int begin = first; begin < end; begin += 16) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            reinterpret_cast<uint4 *>(tile.k[w + 4 * j])[l] = next.k[j];
            reinterpret_cast<uint4 *>(tile.v[w + 4 * j])[l] = next.v[j];
        }
        __syncthreads();
        if (begin + 16 < end)
            next = load(kv, ids, begin + 16, end);
        float dot[2][4] = {};
#pragma unroll
        for (int step = 0; step < 8; step++) {
            int dim = w * 64 + step * 8 + 2 * s;
            U32 a0 = two(&tile.k[g][dim]), a1 = two(&tile.k[g + 8][dim]);
#pragma unroll
            for (int i = 0; i < 2; i++)
                mma(dot[i], a0, a1, qr[i][step]);
        }
#pragma unroll
        for (int i = 0; i < 2; i++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                tile.dot[w][g + j / 2 * 8][8 * i + 2 * s + j % 2] = dot[i][j];
        __syncthreads();
        int k = t % 16;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            int h = t / 16 + 8 * i;
            float u =
                (tile.dot[0][k][h] + tile.dot[1][k][h] + tile.dot[2][k][h] + tile.dot[3][k][h]) *
                (1.44269504f / 16);
            u = begin + k < end ? u : -INFINITY;
            float top = u;
#pragma unroll
            for (int d = 8; d; d /= 2)
                top = fmaxf(top, __shfl_xor_sync(~0u, top, d, 16));
            float old = tile.maximum[h];
            top = fmaxf(top, old);
            float prev = exp2f(old - top), p = exp2f(u - top);
            tile.prob[h][k] = __float2half(p);
#pragma unroll
            for (int d = 8; d; d /= 2)
                p += __shfl_xor_sync(~0u, p, d, 16);
            if (!k) {
                tile.maximum[h] = top;
                tile.old[h] = prev;
                tile.den[h] = fmaf(tile.den[h], prev, p);
            }
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int dim = w * 64 + j * 16;
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int u = 0; u < 4; u++)
                    acc[h][j][u] *= tile.old[8 * h + 2 * s + u % 2];
#pragma unroll
            for (int p = 0; p < 16; p += 8) {
                U32 a0, a1;
                U32 ptr = __cvta_generic_to_shared(&tile.v[p + (l & 7)][dim + ((l >> 3) & 1) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                             : "=r"(a0), "=r"(a1)
                             : "r"(ptr));
#pragma unroll
                for (int h = 0; h < 2; h++)
                    mma(acc[h][j], a0, a1, two(&tile.prob[h * 8 + g][p + 2 * s]));
            }
        }
        __syncthreads();
    }
    if (gridDim.y > 1 && t < 16)
        a.lse[off + t] = tile.maximum[t] + log2f(tile.den[t]);
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int u = 0; u < 4; u++) {
                int head = 8 * h + 2 * s + u % 2;
                int feature = w * 64 + j * 16 + g + 8 * (u / 2);
                float v = acc[h][j][u] / tile.den[head];
                if (gridDim.y == 1)
                    a.out[(row * 16 + head) * 256 + feature] = __float2half(v);
                else
                    a.partial[(off + head) * 256 + feature] = v;
            }
}
__global__ void reduce_splits(Args a, int splits) {
    int h = blockIdx.x, i = threadIdx.x;
    const int row = blockIdx.y;
    a.partial += row * splits * 4096;
    a.lse += row * splits * 16;
    a.out += row * 4096;
    if (a.devpos && splits == 128)
        splits = min(128, (*a.devpos + row + 16) / 16);
    __shared__ float weight[128];
    float m = -INFINITY;
    for (int j = 0; j < splits; j++)
        m = fmaxf(m, a.lse[16 * j + h]);
    if (i < splits)
        weight[i] = exp2f(a.lse[16 * i + h] - m);
    __syncthreads();
    float y = 0, d = 0;
    for (int j = 0; j < splits; j++) {
        float p = weight[j];
        if (p > 0)
            y += a.partial[(j * 16 + h) * 256 + i] * p;
        d += p;
    }
    a.out[h * 256 + i] = __float2half(y / d);
}
} // namespace nano_attention
