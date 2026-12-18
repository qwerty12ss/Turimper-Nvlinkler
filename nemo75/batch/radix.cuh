#pragma once
#include "select.cuh"

// Exact top-2048 in position order, including ties. One query per CTA.
// Larger logits win. We only need the boundary score and the number of
// copies to include at that boundary, never a sorted array of all logits.
namespace wide_radix {
constexpr int T = 512, TOP = nano_index::TOP;
__device__ __forceinline__ int scan32(int x) {
#pragma unroll
    for (int k = 1; k < 32; k *= 2) {
        int y = __shfl_up_sync(~0u, x, k);
        if ((threadIdx.x & 31) >= k)
            x += y;
    }
    return x;
}
__device__ __forceinline__ int exclusive(int x, int *sums) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int a = scan32(x);
    if (lane == 31)
        sums[warp] = a;
    __syncthreads();
    int v = lane < T / 32 ? sums[lane] : 0;
    int b = scan32(v) - v;
    return a - x + __shfl_sync(~0u, b, warp);
}
struct Work {
    unsigned bits;
    int need, start;
    int sums[T / 32];
    int hist[4096];
};
template <int Shift, int Width, bool Group, typename Source>
__device__ __forceinline__ void step(Source scores, int n, Work &w) {
    constexpr int bins = 1 << Width;
    constexpr int items = bins / T;
    constexpr unsigned mask = unsigned(0xffffffffull << (Shift + Width));
    int t = threadIdx.x;
    unsigned match = w.bits;
    int need = w.need;
#pragma unroll
    for (int j = 0; j < items; j++)
        w.hist[t + T * j] = 0;
    __syncthreads();
    for (int i = t; i < n; i += T) {
        unsigned x = nano_index::key(scores[i]);
        if ((x & mask) != match)
            continue;
        int digit = (x >> Shift) & (bins - 1);
        if constexpr (Group) {
            unsigned lanes = __match_any_sync(__activemask(), digit);
            if ((t & 31) == __ffs(lanes) - 1)
                atomicAdd(&w.hist[digit], __popc(lanes));
        } else
            atomicAdd(&w.hist[digit], 1);
    }
    __syncthreads();
    int counts[items], total = 0;
#pragma unroll
    for (int j = 0; j < items; j++) {
        counts[j] = w.hist[bins - 1 - t * items - j];
        total += counts[j];
    }
    int before = exclusive(total, w.sums);
    if (before < need && before + total >= need) {
#pragma unroll
        for (int j = 0; j < items; j++) {
            if (before < need && before + counts[j] >= need) {
                w.bits = match | (unsigned(bins - 1 - t * items - j) << Shift);
                w.need = need - before;
            }
            before += counts[j];
        }
    }
    __syncthreads();
}

template <int V>
__device__ __forceinline__ void emit(const float *scores, int n, int *out, Work &w) {
    int t = threadIdx.x;
    unsigned bits = w.bits;
    for (int base = 0; base < n; base += T * V) {
        // Each thread owns consecutive positions. A single packed prefix
        // sum gives the number of strictly greater and equal scores.
        unsigned gt = 0, eq = 0;
        int i = base + t * V;
#pragma unroll
        for (int j = 0; j < V; j += 4) {
            float4 a = {};
            if (i + j + 3 < n)
                a = *reinterpret_cast<const float4 *>(scores + i + j);
            else if (i + j < n) {
#pragma unroll
                for (int l = 0; l < 4; l++)
                    if (i + j + l < n)
                        reinterpret_cast<float *>(&a)[l] = scores[i + j + l];
            }
#pragma unroll
            for (int l = 0; l < 4; l++) {
                unsigned u = nano_index::key(reinterpret_cast<float *>(&a)[l]);
                if (i + j + l < n) {
                    if (u > bits)
                        gt |= 1u << (j + l);
                    if (u == bits)
                        eq |= 1u << (j + l);
                }
            }
        }
        int count = __popc(gt) + (__popc(eq) << 16);
        int start = w.start, room = w.need;
        int prior = exclusive(count, w.sums);
        int larger = prior & 65535, ties = prior >> 16;
        int pos = start + larger + min(ties, room);
        for (unsigned candidates = gt | eq; candidates; candidates &= candidates - 1) {
            int k = __ffs(candidates) - 1;
            if ((gt & (1u << k)) || ties++ < room)
                out[pos++] = i + k;
        }
        if (t == T - 1) {
            int total = prior + count;
            int taken = min(room, total >> 16);
            w.start = start + (total & 65535) + taken;
            w.need = room - taken;
        }
        __syncthreads();
        if (w.start == TOP)
            break;
    }
}

template <int V, bool Group>
__global__ void select(const float *scores, int stride, int first, int *out) {
    __shared__ Work w;
    int n = first + blockIdx.x + 1;
    if (n <= TOP)
        return;
    int t = threadIdx.x;
    scores += size_t(stride) * blockIdx.x;
    out += blockIdx.x * TOP;
    if (!t) {
        w.need = TOP;
        w.bits = 0;
        w.start = 0;
    }
    __syncthreads();
    step<20, 12, Group>(scores, n, w);
    step<10, 10, false>(scores, n, w);
    step<0, 10, false>(scores, n, w);
    emit<V>(scores, n, out, w);
}
} // namespace wide_radix
