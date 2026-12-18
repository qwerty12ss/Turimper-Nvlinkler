#pragma once
#include "radix.cuh"
// A sample chooses an initial lower bound. Keep positions and FP32 scores
// together in ascending position order. Under/overflow uses full selection.
namespace wide_radix {
// 2 arrays of 3968 words together with Work fit in 48 KiB on SM75.
constexpr int CAP = 3968;
template <int SAMPLE, int GROUP> struct Strided {
    const float *row;
    int n;
    __device__ __forceinline__ float operator[](int j) const {
        constexpr unsigned groups = SAMPLE / GROUP;
        unsigned offset = (blockIdx.x * 23u) % max(1u, unsigned(n / SAMPLE));
        unsigned tile = j / GROUP;
        unsigned base = (tile * unsigned(n / GROUP)) / groups * GROUP;
        return row[min(unsigned(n - 1), base + unsigned(j % GROUP) + offset)];
    }
};
template <int SAMPLE, int GROUP>
__global__ void compact(const float *scores, int stride, int first, int *out) {
    __shared__ Work w;
    __shared__ __align__(16) float buf[2 * CAP];
    __shared__ int size;
    constexpr int V = 8;
    const int n = first + blockIdx.x + 1;
    if (n <= TOP)
        return;
    const int t = threadIdx.x;
    scores += size_t(stride) * blockIdx.x;
    out += blockIdx.x * TOP;
    if (!t) {
        w.need = max(1, (SAMPLE * 2850 + n / 2) / n);
        w.bits = 0;
        w.start = 0;
        size = 0;
    }
    if constexpr (SAMPLE <= 2 * CAP) {
        const int pitch = (n / GROUP) * GROUP;
        const int jitter = (blockIdx.x * 17u) % max(1u, unsigned(n / SAMPLE));
        for (int j = t; j < SAMPLE; j += T) {
            int base =
                int((unsigned(j / GROUP) * unsigned(pitch / GROUP)) / (SAMPLE / GROUP)) * GROUP;
            int idx = min(n - 1, base + j % GROUP + jitter);
            buf[j] = scores[idx];
        }
        __syncthreads();
        step<20, 12, false>(buf, SAMPLE, w);
        step<10, 10, false>(buf, SAMPLE, w);
    } else {
        __syncthreads();
        Strided<SAMPLE, GROUP> sample{scores, n};
        step<20, 12, false>(sample, SAMPLE, w);
        step<10, 10, false>(sample, SAMPLE, w);
    }
    unsigned limit = w.bits;
    int *ids = reinterpret_cast<int *>(buf + CAP);
    __syncthreads();
    // Compact the causal row. One shared prefix scan per V*T elements.
    for (int base = 0; base < n; base += V * T) {
        unsigned mask = 0;
        int i = base + t * V;
        float4 vals[V / 4];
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
            vals[j / 4] = a;
#pragma unroll
            for (int l = 0; l < 4; l++) {
                float v = reinterpret_cast<float *>(&a)[l];
                if (i + j + l < n && nano_index::key(v) >= limit)
                    mask |= 1u << (j + l);
            }
        }
        int count = __popc(mask), old = size, prior = exclusive(count, w.sums);
        int start = old + prior;
#pragma unroll
        for (int k = 0; k < V; k++) {
            if (mask & (1u << k)) {
                if (start < CAP) {
                    buf[start] = reinterpret_cast<float *>(vals)[k];
                    ids[start] = i + k;
                }
                ++start;
            }
        }
        if (t == T - 1)
            size = old + prior + count;
        __syncthreads();
        if (size > CAP)
            break;
    }
    int m = size;
    // A row is shortened only if ALL positions at or above the bound
    // fit, including ties. The bound never directly determines membership.
    bool ok = m >= TOP && m <= CAP;
    if (!t) {

        w.bits = 0;
        w.need = TOP;
        w.start = 0;
    }
    __syncthreads();
    const float *row = ok ? buf : scores;
    int length = ok ? m : n;
    step<20, 12, false>(row, length, w);
    step<10, 10, false>(row, length, w);
    step<0, 10, false>(row, length, w);
    emit<8>(row, length, out, w);
    __syncthreads();
    if (ok)
        for (int j = t; j < TOP; j += T)
            out[j] = ids[out[j]];
}
} // namespace wide_radix
