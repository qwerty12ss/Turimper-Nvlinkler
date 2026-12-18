#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../decode/packing.cuh"
namespace compact75 {
__global__ void store(const unsigned short *src, Word *dst, int *errors) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    Word a = 0, b = 0, c = 0, d = 0;
    uint4 raw = reinterpret_cast<const uint4 *>(src)[i];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        Word z = reinterpret_cast<unsigned short *>(&raw)[k], h = z & 32767, sign = z >> 15;
        Word code = h < 1024 ? h : 896 + (h >> 3);
        if (code >= 4096 || Block::restore(code, sign) != z)
            atomicAdd(errors, 1);
        if (k < 4)
            a |= Word(code & 255) << (8 * k);
        else
            b |= Word(code & 255) << (8 * (k - 4));
        c |= (code >> 8) << (4 * k);
        d |= sign << k;
    }
    int start = (i / 32) * 104;
    dst[start + i % 32] = a;
    dst[start + 32 + i % 32] = b;
    dst[start + 64 + i % 32] = c;
    reinterpret_cast<unsigned char *>(dst + start + 96)[i % 32] = d;
}
extern "C" int store_dense(int n, const unsigned short *src, Word *dst, int *errors,
                           cudaStream_t stream) {
    if (n <= 0 || n % 128)
        return -1;
    store<<<n / 128, 128, 0, stream>>>(src, dst, errors);
    return int(cudaGetLastError());
}
template <int stripe> __global__ void gather(const Word *lo, const Word *hi, uint4 *dst, int n) {
    for (int i = blockDim.x * blockIdx.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        Block a, b;
        if constexpr (stripe >= 0)
            b.load(hi, i);
        a.load(lo, i);
        if constexpr (stripe == -1) {
            dst[i] = a.unpack();
        } else if constexpr (stripe == 0) {
            dst[i] = a.unpack();
            dst[i + n] = b.unpack();
        } else {
            int base = i + (i / stripe) * stripe;
            dst[base] = a.unpack();
            dst[base + stripe] = b.unpack();
        }
    }
}
extern "C" int restore_dense(int stripe, int n, const Word *lo, const Word *hi, uint4 *dst,
                             cudaStream_t s) {
    if (n <= 0 || n % 128)
        return -1;
    if (stripe == -1)
        gather<-1><<<512, 128, 0, s>>>(lo, nullptr, dst, n);
    else if (stripe == 11)
        gather<3072><<<256, 256, 0, s>>>(lo, hi, dst, n);
    else if (stripe == 12)
        gather<1><<<256, 256, 0, s>>>(lo, hi, dst, n);
    else if (stripe == 0)
        gather<0><<<256, 256, 0, s>>>(lo, hi, dst, n);
    else
        return -2;
    return int(cudaGetLastError());
}
} // namespace compact75
