#pragma once
#include <stdint.h>
// Raw CUDA allocations are aligned. A tagged scale pointer identifies a table
// with one 32-bit offset per 256 exponents. The low bit marks raw pages.
__device__ __forceinline__ unsigned exponent_at(const unsigned char *scale, int i) {
    if (!(reinterpret_cast<uintptr_t>(scale) & 1))
        return scale[i];
    auto base = scale - 1;
    unsigned off = reinterpret_cast<const unsigned *>(base)[i >> 8];
    unsigned col = i & 255;
    if (off & 1)
        return base[off - 1 + col];
    return 119 + ((base[off + (col >> 2)] >> (2 * (col & 3))) & 3);
}

// An optional stable table keeps CUDA graphs valid during capacity changes.
// The ordinary layout is still contiguous, including for the draft model.
__device__ __forceinline__ const unsigned char *resident_page(const unsigned char *data, int slot,
                                                              int stride) {
    if (reinterpret_cast<uintptr_t>(data) & 1)
        return reinterpret_cast<const unsigned char *const *>(data - 1)[slot];
    return data + slot * stride;
}
