#pragma once
#include <cuda_runtime.h>
// Exact per-row order statistic. Repeated scores are resolved by position.
// All output positions are emitted in ascending order to improve KV locality.
namespace nano_index {
constexpr int TOP = 2048;
__device__ unsigned key(float x) {
    unsigned v = __float_as_uint(x == 0.f ? 0.f : x);
    return v ^ ((int(v) < 0) ? 0xffffffffu : 0x80000000u);
}
template <int THREADS = 512>
__global__ void select(const float *scores, int stride, int first, const int *pos, int *ids) {
    int n = (pos ? *pos : first) + blockIdx.x + 1;
    if (n <= TOP)
        return;
    const int t = threadIdx.x;
    scores += size_t(blockIdx.x) * stride;
    ids += blockIdx.x * TOP;
    __shared__ int hist[256], bucket, need, start, prev[THREADS / 32];
    unsigned mask = 0, bits = 0;
    if (t == 0)
        need = TOP;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256)
            hist[t] = 0;
        __syncthreads();
        for (int i = t; i < n; i += THREADS) {
            unsigned u = key(scores[i]);
            if ((u & mask) == bits)
                atomicAdd(&hist[(u >> shift) & 255], 1);
        }
        __syncthreads();
        if (t == 0) {
            int remaining = need;
            for (int i = 255; i >= 0; i--) {
                if (hist[i] >= remaining) {
                    bucket = i;
                    need = remaining;
                    break;
                }
                remaining -= hist[i];
            }
        }
        __syncthreads();
        bits |= unsigned(bucket) << shift;
        mask |= 255u << shift;
        __syncthreads();
    }
    // Compute two prefix sums in one word. Both totals are <= THREADS.
    if (t == 0)
        start = 0;
    __syncthreads();
    int lane = t % 32, warp = t / 32;
    for (int begin = 0; begin < n; begin += THREADS) {
        int i = begin + t;
        unsigned v = i < n ? key(scores[i]) : 0u;
        unsigned gt = __ballot_sync(~0u, i < n && v > bits),
                 eq = __ballot_sync(~0u, i < n && v == bits);
        if (!lane)
            prev[warp] = __popc(gt) + (__popc(eq) << 16);
        __syncthreads();
        int base = 0;
#pragma unroll
        for (int j = 0; j < THREADS / 32; j++)
            if (j < warp)
                base += prev[j];
        unsigned pre = (1u << lane) - 1;
        int g = (base & 65535) + __popc(gt & pre), e = (base >> 16) + __popc(eq & pre);
        int room = need, off = start;
        if (i < n && (v > bits || (v == bits && e < room)))
            ids[off + g + min(e, room)] = i;
        __syncthreads();
        if (t == THREADS - 1) {
            int ties = min(room, (base >> 16) + __popc(eq));
            start = off + (base & 65535) + __popc(gt) + ties;
            need = room - ties;
        }
        __syncthreads();
        if (start >= TOP)
            break;
    }
}
} // namespace nano_index
