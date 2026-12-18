// Reassemble the original row order from two decode shards. One workspace
// and one queue per owner, so no additional full weight copies are retained.
#include <cuda_runtime.h>
#include <stdint.h>
template <int stripe>
__global__ void assemble(const uint4 *lo, const uint4 *hi, uint4 *dst, int n) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint4 u = hi[i], v = lo[i];
        if constexpr (stripe == 0) {
            dst[i] = v;
            dst[i + n] = u;
        } else if constexpr (stripe == 1) {
            dst[2 * i] = v;
            dst[2 * i + 1] = u;
        } else {
            int base = i + (i / stripe) * stripe;
            dst[base] = v;
            dst[base + stripe] = u;
        }
    }
}
extern "C" int reassemble(int mode, int stripe, int n, const uint4 *lo, const uint4 *hi, uint4 *dst,
                          cudaStream_t s) {
    if (mode < 0 || mode > 4096 || n <= 0)
        return -1;
    if (!mode && !stripe) {
        cudaError_t e =
            cudaMemcpyAsync(dst + n, hi, n * sizeof(uint4), cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess)
            return int(e);
        return int(cudaMemcpyAsync(dst, lo, n * sizeof(uint4), cudaMemcpyDeviceToDevice, s));
    }
    int blocks = mode ? mode : 256;
    if (stripe == 11)
        assemble<3072><<<blocks, 256, 0, s>>>(lo, hi, dst, n);
    else if (stripe == 12)
        assemble<1><<<blocks, 256, 0, s>>>(lo, hi, dst, n);
    else
        assemble<0><<<blocks, 256, 0, s>>>(lo, hi, dst, n);
    return int(cudaGetLastError());
}
