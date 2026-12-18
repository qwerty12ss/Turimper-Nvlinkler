template <bool down, int R>
__global__ void single(Bank bank, const Route *routes, const float *tmp, float *out,
                             const Plan *plan, const U *scratch, int first) {
    constexpr int K = down ? H : L, N = down ? L : H;
    int j = blockIdx.y + first;
    const Route *rt = routes + j / T;
    int id = rt->ids[j % T], slot = plan->slot[j];
    int row = (blockIdx.x * 4 + threadIdx.x / 32) * R, lane = threadIdx.x % 32;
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
                if constexpr (true) {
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
