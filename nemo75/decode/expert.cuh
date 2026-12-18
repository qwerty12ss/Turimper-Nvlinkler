// Window-specific expert input planning. Each original route remains present.
// For misses, a verifier may overlap a bounded UVA read with the dense branch.
namespace verify75 {
struct Plan {
    int jobs, slot[T * WMAX], ids[T * WMAX], dest[T * WMAX];
};
#include "retain.cuh"
static Plan *plans[2];
static U *staging[2];
static int expert_mode = 0;
__global__ void make_plan(Bank bank, Route *routes, Plan *plan, int cells) {
    int i = threadIdx.x;
    __shared__ int id[64];
    if (i < cells)
        id[i] = routes[i / T].ids[i % T];
    __syncthreads();
    if (i == 0) {
        int n = 0;
        for (int j = 0; j < cells; j++) {
            int e = id[j], slot = bank.slot[e];
            if (slot < 0) {
                int k = 0;
                for (; k < n && plan->ids[k] != e; k++)
                    ;
                if (k == n) {
                    plan->dest[n] = -1;
                    plan->ids[n++] = e;
                }
                slot = -1 - k;
            }
            plan->slot[j] = slot;
        }
        plan->jobs = n;
    }
}
template <int CTA, int side>
__device__ __forceinline__ void transfer_pages(Bank bank, const Plan *plan, U *scratch) {
    constexpr int words = 2 * BYTES / 16;
    // side -1 copies a whole page, 0 and 1 address disjoint projections.
    constexpr int size = side < 0 ? words : words / 2;
    static_assert(size % (CTA * 128) == 0);
    constexpr int passes = size / (CTA * 128);
    int i = (side == 1 ? words / 2 : 0) + threadIdx.x + blockIdx.x * 128;
    int jobs = plan->jobs;
    for (int j = 0; j < jobs; j++) {
        const uint4 *src = reinterpret_cast<const uint4 *>(bank.host) + plan->ids[j] * words;
        int pos = plan->dest[j];
        uint4 *dst = pos < 0 ? reinterpret_cast<uint4 *>(scratch) + j * words
                             : reinterpret_cast<uint4 *>(
                                   const_cast<U *>(resident_page(bank.gpu, pos, 2 * BYTES)));
#pragma unroll 6
        for (int k = 0; k < passes; k++)
            dst[i + 128 * CTA * k] = src[i + 128 * CTA * k];
    }
}
template <int CTA, int side = -1> __global__ void stage(Bank b, const Plan *p, U *scratch) {
    transfer_pages<CTA, side>(b, p, scratch);
}
__device__ __forceinline__ void unpack4(unsigned w, float *z) {
    // Unlike the prefill kernel, decode uses FP32 local dot products and
    // applies E8M0 after summation. Decode E2M1 pairs exactly using half2.
    unsigned v = (w & 0x000f000fu);
    unsigned bits = ((v & 0x00070007u) << 9) | ((v & 0x00080008u) << 12);
    float2 pair = __half22float2(*reinterpret_cast<half2 *>(&bits));
    z[0] = pair.x * 16384.f;
    z[4] = pair.y * 16384.f;
}
template <bool down, bool staged, bool pairs>
__global__ void fast(Bank bank, const Route *routes, const float *tmp, float *out, const Plan *plan,
                     const U *scratch) {
    constexpr int K = down ? H : L, N = down ? L : H;
    int b = blockIdx.x, j = blockIdx.y;
    const Route *rt = routes + j / T;
    int id = rt->ids[j % T], slot = staged ? plan->slot[j] : bank.slot[id];
    int row = b * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const U *w = slot >= 0
                     ? resident_page(bank.gpu, slot, 2 * BYTES)
                     : (staged ? scratch + (-slot - 1) * 2 * BYTES : bank.host + id * 2 * BYTES);
    w += (down ? BYTES : 0) + row * (K / 2);
    int scale_start = id * (2 * BYTES / 16) + (down ? BYTES / 16 : 0) + row * (K / 32);
    const float *x = down ? tmp + j * H : rt->x;
    float acc = 0;
#pragma unroll
    for (int g = lane; g < K / 32; g += 32) {
        uint4 a = reinterpret_cast<const uint4 *>(w)[g];
        float f = __uint_as_float(exponent_at(bank.scale, scale_start + g) << 23);
        float v = 0;
#pragma unroll
        for (int y = 0; y < 4; y++) {
            unsigned u = reinterpret_cast<unsigned *>(&a)[y];
            float vals[8];
            if constexpr (pairs) {
#pragma unroll
                for (int k = 0; k < 4; k++)
                    unpack4(u >> (k * 4), vals + k);
            }
#pragma unroll
            for (int k = 0; k < 8; k++) {
                float c = pairs ? vals[k] : fp4(u >> (k * 4));
                v = fmaf(c, x[(y * 8 + k) * (K / 32) + g], v);
            }
        }
        acc += v * f;
    }
    acc = sum(acc);
    if (lane == 0)
        out[j * N + (down ? row : (row % 32) * (N / 32) + row / 32)] =
            down ? acc * rt->weights[j % T] : act(acc);
}
#include "permute.cuh"
static int panel_mode = 4;
static void adaptive(Bank b, int layer, int d, Route *in, float *tmp, float *partial, int width,
                     cudaStream_t s) {
    Policy policy = policies[layer][d];
    Plan *a = policy.plan;
    U *scratch = policy.stage;
    replace<<<1, E, 0, s>>>(b, policy, in, width * T);
    // The overlap path needs 16 copy blocks. In single-token greedy
    // mode T=10, so complete both copies before starting either GEMV.
    if (panel_mode == 4 && width * T >= 16) {
        stage<16, 0><<<16, 128, 0, s>>>(b, a, scratch);
        panel_expert<false, 4, true, true, true>
            <<<dim3(T * width, 1 + H / 16), 128, 0, s>>>(b, in, nullptr, tmp, a, scratch);
        panel_expert<true, 2, true, true>
            <<<dim3(T * width, L / 8), 128, 0, s>>>(b, in, tmp, partial, a, scratch);
        return;
    }
    stage<16><<<16, 128, 0, s>>>(b, a, scratch);
    if (panel_mode >= 3) {
        panel_expert<false, 4, true, true>
            <<<dim3(T * width, H / 16), 128, 0, s>>>(b, in, nullptr, tmp, a, scratch);
        panel_expert<true, 2, true, true>
            <<<dim3(T * width, L / 8), 128, 0, s>>>(b, in, tmp, partial, a, scratch);
        return;
    }
    if (panel_mode) {
        if (panel_mode == 1)
            panel_expert<false, 4, true>
                <<<dim3(H / 16, T * width), 128, 0, s>>>(b, in, nullptr, tmp, a, scratch);
        else
            panel_expert<false, 2, true>
                <<<dim3(H / 8, T * width), 128, 0, s>>>(b, in, nullptr, tmp, a, scratch);
        panel_expert<true, 2, true>
            <<<dim3(L / 8, T * width), 128, 0, s>>>(b, in, tmp, partial, a, scratch);
        return;
    }
    fast<false, true, true><<<dim3(H / 4, T * width), 128, 0, s>>>(b, in, nullptr, tmp, a, scratch);
    fast<true, true, true><<<dim3(L / 4, T * width), 128, 0, s>>>(b, in, tmp, partial, a, scratch);
}
template <int W> static void route_work(Bank b, int layer, int d, Buffer *p, cudaStream_t s) {
    if (policies[layer][d].score) {
        adaptive(b, layer, d, p->input, p->tmp, p->partial, W, s);
        return;
    }
    int mode = expert_mode;
    auto a = plans[d];
    auto scratch = staging[d];
    if (mode >= 2) {
        make_plan<<<1, 64, 0, s>>>(b, p->input, a, W * T);
        if (mode == 4)
            stage<16><<<16, 128, 0, s>>>(b, a, scratch);
        else if (mode == 5)
            stage<96><<<96, 128, 0, s>>>(b, a, scratch);
        else
            stage<32><<<32, 128, 0, s>>>(b, a, scratch);
    }
#define LAUNCH(staged, pairs)                                                                      \
    fast<false, staged, pairs>                                                                     \
        <<<dim3(H / 4, T * W), 128, 0, s>>>(b, p->input, nullptr, p->tmp, a, scratch);             \
    fast<true, staged, pairs>                                                                      \
        <<<dim3(L / 4, T * W), 128, 0, s>>>(b, p->input, p->tmp, p->partial, a, scratch)
    if (!mode) {
        expert<false><<<dim3(H / 4, T, W), 128, 0, s>>>(b, p->input, nullptr, p->tmp);
        expert<true><<<dim3(L / 4, T, W), 128, 0, s>>>(b, p->input, p->tmp, p->partial);
    } else if (mode == 1) {
        LAUNCH(false, true);
    } else if (mode == 2) {
        LAUNCH(true, false);
    } else {
        LAUNCH(true, true);
    }
#undef LAUNCH
}
} // namespace verify75
