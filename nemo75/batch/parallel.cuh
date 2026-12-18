#pragma once
#include "select.cuh"
// One or a handful of queries. Share long rows across many CTAs. All radix
// passes and ties use the same ordering as the many-row prefill path.
namespace parallel_select {
constexpr int N = 524288, CHUNK = 256, BLOCKS = N / CHUNK;
static_assert(BLOCKS == 2 * 1024, "scan consumes two adjacent counts per thread");
struct Scratch {
    unsigned bits;
    int need;
    int hist[256];
    int2 counts[N / CHUNK];
};
template <int shift>
__global__ void histogram(const float *scores, int stride, const int *pos, Scratch *u) {
    const int row = blockIdx.y, n = *pos + row + 1;
    if (n <= 2048)
        return;
    u += row;
    scores += row * stride;
    __shared__ int hist[256];
    const int t = threadIdx.x;
    hist[t] = 0;
    __syncthreads();
    constexpr unsigned mask = unsigned(0xffffffffull << (shift + 8));
    unsigned prefix = u->bits;
    for (int i = blockIdx.x * 256 + t; i < n; i += gridDim.x * 256) {
        unsigned x = nano_index::key(scores[i]);
        if ((x & mask) != prefix)
            continue;
        int digit = (x >> shift) & 255;
        if constexpr (shift == 24) {
            unsigned lanes = __match_any_sync(__activemask(), digit);
            if ((t & 31) == __ffs(lanes) - 1)
                atomicAdd(hist + digit, __popc(lanes));
        } else
            atomicAdd(hist + digit, 1);
    }
    __syncthreads();
    if (hist[t])
        atomicAdd(u->hist + t, hist[t]);
}
__device__ int prefix32(int x) {
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        int y = __shfl_up_sync(~0u, x, i);
        if ((threadIdx.x & 31) >= i)
            x += y;
    }
    return x;
}
template <int shift> __global__ void threshold(Scratch *u) {
    u += blockIdx.x;
    int t = threadIdx.x, need = shift == 24 ? 2048 : u->need;
    int v[8], s = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i = 255 - (t * 8 + j);
        v[j] = u->hist[i];
        u->hist[i] = 0;
        s += v[j];
    }
    int a = prefix32(s) - s;
    if (a < need && a + s >= need) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            if (a < need && a + v[j] >= need) {
                u->bits |= unsigned(255 - (t * 8 + j)) << shift;
                u->need = need - a;
            }
            a += v[j];
        }
    }
}
template <bool emit>
__global__ void count_emit(const float *scores, int stride, const int *pos, Scratch *u, int *ids) {
    int row = blockIdx.y, n = *pos + row + 1;
    if (n <= 2048)
        return;
    u += row;
    int t = threadIdx.x, g = t / 32, l = t % 32, i = blockIdx.x * 256 + t;
    unsigned bits = u->bits, v = i < n ? nano_index::key(scores[row * stride + i]) : 0u;
    unsigned gt = __ballot_sync(~0u, i < n && v > bits),
             eq = __ballot_sync(~0u, i < n && v == bits);
    __shared__ int counts[8];
    if (!l)
        counts[g] = __popc(gt) + (__popc(eq) << 16);
    __syncthreads();
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        if (!emit || j < g)
            s += counts[j];
    if constexpr (!emit) {
        if (!t)
            u->counts[blockIdx.x] = make_int2(s & 65535, s >> 16);
    } else {
        int2 off = u->counts[blockIdx.x];
        unsigned pre = (1u << l) - 1;
        int a = off.x + (s & 65535) + __popc(gt & pre);
        int b = off.y + (s >> 16) + __popc(eq & pre);
        if (i < n && (v > bits || (v == bits && b < u->need)))
            ids[row * 2048 + a + min(b, u->need)] = i;
    }
}
__global__ void scan(Scratch *u) {
    u += blockIdx.x;
    int i = threadIdx.x, g = i / 32, l = i % 32;
    // 2048 tiles exceed the hardware CTA limit. First scan pairs of
    // tiles, then recover the exclusive offsets within each pair.
    int2 a = u->counts[2 * i], b = u->counts[2 * i + 1];
    int dx = a.x + b.x, dy = a.y + b.y;
    int x = prefix32(dx), y = prefix32(dy);
    __shared__ int2 sums[32];
    if (l == 31)
        sums[g] = make_int2(x, y);
    __syncthreads();
    int2 z = sums[l];
    int ox = prefix32(z.x) - z.x, oy = prefix32(z.y) - z.y;
    x += __shfl_sync(~0u, ox, g) - dx;
    y += __shfl_sync(~0u, oy, g) - dy;
    u->counts[2 * i] = make_int2(x, y);
    u->counts[2 * i + 1] = make_int2(x + a.x, y + a.y);
}
static void run(int rows, int stride, const float *scores, const int *pos, int *ids, Scratch *tmp,
                cudaStream_t s) {
    cudaMemsetAsync(tmp, 0, rows * sizeof(Scratch), s);
#define ROUND(j)                                                                                   \
    histogram<j><<<dim3(128, rows), 256, 0, s>>>(scores, stride, pos, tmp);                        \
    threshold<j><<<rows, 32, 0, s>>>(tmp)
    ROUND(24);
    ROUND(16);
    ROUND(8);
    ROUND(0);
#undef ROUND
    count_emit<false><<<dim3(BLOCKS, rows), 256, 0, s>>>(scores, stride, pos, tmp, ids);
    scan<<<rows, 1024, 0, s>>>(tmp);
    count_emit<true><<<dim3(BLOCKS, rows), 256, 0, s>>>(scores, stride, pos, tmp, ids);
}
} // namespace parallel_select
