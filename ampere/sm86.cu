// The state compactor operates on bytes, not on SM75-specific MMA fragments.
// Compile the original tree and the Ampere routes for the same CUDA ABI.
#include "../tree75.cu"

namespace sm86 {
// A single CTA builds the sorted and padded Marlin routing buffers for K7.
// Two masks per expert encode its 64 possible (token, choice) pairs.
template <typename Id>
__global__ void align64(const Id *ids, int *rows, int *experts, int *padded) {
    __shared__ unsigned masks[2][256];
    __shared__ int totals[8];
    __shared__ int base[256];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    masks[0][t] = masks[1][t] = 0;
    rows[t] = rows[t + 256] = 64;
    if (t < 64) experts[t] = -1;
    __syncthreads();
    int expert = -1;
    if (t < 64) {
        expert = static_cast<int>(ids[t]);
        if (static_cast<unsigned>(expert) < 256)
            atomicOr(&masks[warp][expert], 1u << lane);
    }
    __syncthreads();
    // Compute padded block counts even for repeated expert IDs within a row.
    const int blocks = (__popc(masks[0][t]) + __popc(masks[1][t]) + 7) / 8;
    int prefix = blocks;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int v = __shfl_up_sync(0xffffffffu, prefix, step);
        if (lane >= step) prefix += v;
    }
    if (lane == 31) totals[warp] = prefix;
    __syncthreads();
    int first = prefix - blocks;
    #pragma unroll
    for (int w = 0; w < 8; ++w)
        if (w < warp) first += totals[w];
    base[t] = first * 8;
    for (int k = 0; k < blocks; ++k) experts[first + k] = t;
    if (t == 255) *padded = (first + blocks) * 8;
    __syncthreads();
    if (t < 64 && static_cast<unsigned>(expert) < 256) {
        const unsigned before = (1u << lane) - 1;
        const int offset = __popc(masks[warp][expert] & before)
            + (warp ? __popc(masks[0][expert]) : 0);
        rows[base[expert] + offset] = t;
    }
}
}

extern "C" int align_routes(const void *ids, int bytes, int *rows, int *experts,
                            int *padded, cudaStream_t stream) {
    if (bytes == 4)
        sm86::align64<<<1,256,0,stream>>>(static_cast<const int*>(ids), rows, experts, padded);
    else if (bytes == 8)
        sm86::align64<<<1,256,0,stream>>>(static_cast<const int64_t*>(ids), rows, experts, padded);
    else return cudaErrorInvalidValue;
    return cudaPeekAtLastError();
}
