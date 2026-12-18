#pragma once
// Reduce complete target rows with the same tie rule as torch.argmax.
// Only the two small arrays of IDs are published to mapped host memory.
namespace pick75 {
struct Pair {
    unsigned code;
    int id;
};
__device__ __forceinline__ void update(Pair &a, unsigned x, int j) {
    if (x > a.code || (x == a.code && j < a.id))
        a = {x, j};
}
__device__ __forceinline__ void warp(Pair &a) {
#pragma unroll
    for (int k = 16; k; k /= 2) {
        unsigned code = __shfl_xor_sync(~0u, a.code, k);
        int id = __shfl_xor_sync(~0u, a.id, k);
        update(a, code, id);
    }
}
template <bool last>
__global__ void reduce_rows(const float *values, Pair *tmp, const int *guesses, int *published) {
    int i = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    Pair a = {0, V};
    if constexpr (last) {
        a = tmp[row * 256 + i];
    } else {
        const float4 v = reinterpret_cast<const float4 *>(values + row * V)[i];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float s = reinterpret_cast<const float *>(&v)[k];
            unsigned u = isnan(s) ? ~0u : nano_index::key(s);
            update(a, u, 4 * i + k);
        }
    }
    warp(a);
    __shared__ Pair winners[8];
    int t = threadIdx.x;
    if (!(t & 31))
        winners[t / 32] = a;
    __syncthreads();
    if (t < 32) {
        a = t < 8 ? winners[t] : Pair{0, V};
        warp(a);
        if (!t) {
            if constexpr (last) {
                published[row] = a.id;
                published[row + WMAX] = guesses[row];
                __threadfence_system();
            } else
                tmp[row * 256 + blockIdx.x] = a;
        }
    }
}
static int *cpu_ids;
static void run(int w, const float *x, const int *tokens, float *scratch, cudaStream_t s) {
    if (!cpu_ids)
        return;
    static_assert(V == 256 * 256 * 4 && WMAX * 256 * 2 <= 3 * D);
    Pair *p = reinterpret_cast<Pair *>(scratch);
    reduce_rows<false><<<dim3(256, w), 256, 0, s>>>(x, p, tokens, cpu_ids);
    reduce_rows<true><<<dim3(1, w), 256, 0, s>>>(x, p, tokens, cpu_ids);
}
} // namespace pick75
