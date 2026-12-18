#pragma once
// Four E2M1 nibbles give exactly four high bytes of binary16. PRMT's
// sign replication gives 0xff for a negative nibble and 0x80 otherwise.
__device__ __forceinline__ void expand_bytes(unsigned code, float *out) {
    unsigned signs;
    constexpr unsigned high = 0x80808080u;
    asm("prmt.b32 %0,%1,%1,%2;" : "=r"(signs) : "r"(high), "r"(code));
    unsigned mag = __byte_perm(0x3e3c3800u, 0x46444240u, code & 0x7777u);
    unsigned bytes = mag | ((signs << 1) & high);
    unsigned a = __byte_perm(bytes, 0, 0x1404u);
    unsigned b = __byte_perm(bytes, 0, 0x3424u);
    float2 first = __half22float2(*reinterpret_cast<half2 *>(&a));
    float2 last = __half22float2(*reinterpret_cast<half2 *>(&b));
    out[0] = first.x;
    out[1] = first.y;
    out[2] = last.x;
    out[3] = last.y;
}

template <bool down, int R, bool permute, bool interleave = false, bool overlap = false>
__global__ void panel_expert(Bank bank, const Route *routes, const float *tmp, float *out,
                             const Plan *plan, U *scratch) {
    constexpr int K = down ? H : L, N = down ? L : H;
    // Neighbouring CTAs read the same row tile across routes. Repeated
    // experts can reuse resident L2 lines without regrouping the routes.
    int j = interleave ? blockIdx.x : blockIdx.y;
    int tile = interleave ? blockIdx.y : blockIdx.x;
    if constexpr (overlap) {
        // Launch a single wave of UVA copy CTAs before compute CTAs.
        // TP uses at least two rows, so there are at least 20 x blocks.
        static_assert(interleave && !down);
        if (!tile) {
            if (j < 16)
                transfer_pages<16, 1>(bank, plan, scratch);
            return;
        }
        --tile;
    }
    const Route *rt = routes + j / T;
    int id = rt->ids[j % T], slot = plan->slot[j];
    int row = (tile * 4 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
    const U *w =
        slot >= 0 ? resident_page(bank.gpu, slot, 2 * BYTES) : scratch + (-slot - 1) * 2 * BYTES;
    w += (down ? BYTES : 0) + row * (K / 2);
    int scale_start = id * (2 * BYTES / 16) + (down ? BYTES / 16 : 0) + row * (K / 32);
    const float *x = down ? tmp + j * H : rt->x;
    float acc[R] = {};
#pragma unroll
    for (int g = lane; g < K / 32; g += 32) {
        uint4 blocks[R];
        float scale[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            blocks[r] = reinterpret_cast<const uint4 *>(w)[r * (K / 32) + g];
            scale[r] =
                __uint_as_float(exponent_at(bank.scale, scale_start + r * (K / 32) + g) << 23);
        }
        float partial[R] = {};
#pragma unroll
        for (int y = 0; y < 4; y++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                unsigned u = reinterpret_cast<unsigned *>(&blocks[r])[y];
                float vals[8];
                if constexpr (permute) {
                    expand_bytes(u, vals);
                    expand_bytes(u >> 16, vals + 4);
                } else {
#pragma unroll
                    for (int k = 0; k < 4; k++)
                        unpack4(u >> (k * 4), vals + k);
                }
#pragma unroll
                for (int k = 0; k < 8; k++)
                    partial[r] = fmaf(vals[k], x[(y * 8 + k) * (K / 32) + g], partial[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++)
            acc[r] += partial[r] * scale[r];
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        int idrow = row + r;
        float result = sum(acc[r]);
        if (lane == 0)
            out[j * N + (down ? idrow : (idrow % 32) * (N / 32) + idrow / 32)] =
                down ? result * rt->weights[j % T] : act(result);
    }
}
