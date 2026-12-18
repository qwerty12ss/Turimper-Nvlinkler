#pragma once
namespace compact75 {
// 32 groups of eight halfs in 104 words. Keep all subnormal mantissas.
// For normal values round-tripped from BF16, the bottom 3 bits are zero.
using Word = unsigned;
struct Block {
    Word a, b, c, d;
    __device__ __forceinline__ void load(const Word *p, int i) {
        int base = (i / 32) * 104;
        int offset = base + i % 32;
        a = p[offset];
        b = p[offset + 32];
        c = p[offset + 64];
        d = reinterpret_cast<const unsigned char *>(p + base + 96)[i % 32];
    }
    __device__ __forceinline__ static unsigned short restore(int code, Word sign) {
        return static_cast<unsigned short>(max(code, 8 * code - 7168) | (sign << 15));
    }
    __device__ __forceinline__ unsigned short at(int k) const {
        int code = (((k < 4 ? a : b) >> (8 * (k % 4))) & 255) | (((c >> (4 * k)) & 15) << 8);
        return restore(code, (d >> k) & 1);
    }
    __device__ __forceinline__ uint4 unpack() const {
        uint4 row;
#pragma unroll
        for (int k = 0; k < 8; k++)
            reinterpret_cast<unsigned short *>(&row)[k] = at(k);
        return row;
    }
};
} // namespace compact75
