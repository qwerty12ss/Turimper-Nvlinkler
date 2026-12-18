#pragma once
namespace many_query {
template <int W, int lanes = 16, int side = 0>
__global__ void score(const float *query, const float *kw, half *const *table, const int *pos,
                      float *scores, int stride, int cut = 0) {
    const int n = side == 2 ? cut + W : *pos + W;
    const int end = side == 2 ? cut : n;
    if (n <= 2048)
        return;
    const half *keys = table[1];
    const int l = threadIdx.x % lanes;
    float q[W][4][8];
#pragma unroll
    for (int t = 0; t < W; t++)
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
            for (int j = 0; j < 8; j++)
                q[t][h][j] = __half2float(__float2half(query[t * 512 + h * 128 + l * 8 + j]));
    for (int r = (side == 1 ? cut : 0) + (blockIdx.x * blockDim.x + threadIdx.x) / lanes; r < end;
         r += gridDim.x * blockDim.x / lanes) {
        uint4 w = *reinterpret_cast<const uint4 *>(keys + r * 128 + l * 8);
        float s[W][4] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = __half2float(reinterpret_cast<half *>(&w)[j]);
#pragma unroll
            for (int t = 0; t < W; t++)
#pragma unroll
                for (int h = 0; h < 4; h++)
                    s[t][h] += v * q[t][h][j];
        }
#pragma unroll
        for (int t = 0; t < W; t++) {
            float y = 0;
#pragma unroll
            for (int h = 0; h < 4; h++) {
#pragma unroll
                for (int j = 8; j; j /= 2)
                    s[t][h] += __shfl_xor_sync(__activemask(), s[t][h], j, 16);
                y += kw[t * 132 + 128 + h] * fmaxf(0.f, s[t][h]);
            }
            if (!l && r < n - W + 1 + t)
                scores[t * stride + r] = y;
        }
    }
}
} // namespace many_query
