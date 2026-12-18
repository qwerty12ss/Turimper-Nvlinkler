#pragma once
#include "parallel.cuh"
#include "mqa.cuh"
#include <cstdint>

struct IndexLayer {
    half **table;
    const half *q, *kw;
    const float *qw, *qb, *kwt, *kb;
};
namespace nano_decode {
struct Temp {
    float x[D], q[512], kw[132], keys[128];
    half query[4096], context[4096];
    float scores[parallel_select::N], partial[128 * 4096], lse[128 * 16];
    int ids[2048];
    parallel_select::Scratch scratch;
};
static Temp *temp[2];
template <int N, int STRIDE = N>
__global__ void ln(const float *x, const float *w, const float *b, float *y) {
    x += blockIdx.x * STRIDE;
    y += blockIdx.x * N;
    constexpr int per = N / 128;
    int i = threadIdx.x;
    float r[per], a = 0;
#pragma unroll
    for (int j = 0; j < per; j++) {
        r[j] = x[i + j * 128];
        a += r[j];
    }
    a = reduce(a) / N;
    float v = 0;
#pragma unroll
    for (int j = 0; j < per; j++) {
        r[j] -= a;
        v += r[j] * r[j];
    }
    float inv = rsqrtf(reduce(v) / N + 1.e-6f);
#pragma unroll
    for (int j = 0; j < per; j++)
        y[i + j * 128] = r[j] * inv * w[i + j * 128] + b[i + j * 128];
}
__global__ void save(Temp *u, half **table, const float *z, const int *pos) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    u->query[i] = __float2half(z[i]);
    if (i < 512)
        table[0][*pos * 512 + i] = __float2half(z[4096 + i]);
    if (i < 128)
        table[1][*pos * 128 + i] = __float2half(u->keys[i]);
}
__device__ void score_row(const float *query, const float *kw, float *scores, half **table, int n) {
    if (n <= 2048)
        return;
    const half *keys = table[1];
    const int lane = threadIdx.x % 16;
    float q[4][8];
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
        for (int j = 0; j < 8; j++)
            q[h][j] = __half2float(__float2half(query[h * 128 + lane * 8 + j]));
    for (int r = blockIdx.x * 8 + threadIdx.x / 16; r < n; r += gridDim.x * 8) {
        uint4 w = *reinterpret_cast<const uint4 *>(keys + r * 128 + lane * 8);
        float s[4] = {};
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float v = __half2float(reinterpret_cast<half *>(&w)[j]);
#pragma unroll
            for (int h = 0; h < 4; h++)
                s[h] += v * q[h][j];
        }
        float y = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
#pragma unroll
            for (int j = 8; j; j /= 2)
                s[h] += __shfl_xor_sync(__activemask(), s[h], j, 16);
            y += kw[128 + h] * fmaxf(0.f, s[h]);
        }
        if (lane == 0)
            scores[r] = y;
    }
}
__global__ void score(Temp *u, half **table, const int *pos) {
    score_row(u->q, u->kw, u->scores, table, *pos + 1);
}
__global__ void unpack(const half *x, float *y, float *peer = nullptr) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    y[i] = __half2float(x[i]);
    if (peer)
        peer[i] = y[i];
}
static void apply(const IndexLayer &a, const float *x, const float *mix, const int *pos, float *y,
                  int d, cudaStream_t s, bool large = false) {
    Temp *u = temp[d];
    ln<D><<<1, 128, 0, s>>>(x, a.qw, a.qb, u->x);
    mat<D><<<128, 128, 0, s>>>(a.q, u->x, u->q);
    mat<D><<<33, 128, 0, s>>>(a.kw, x, u->kw);
    ln<128><<<1, 128, 0, s>>>(u->kw, a.kwt, a.kb, u->keys);
    save<<<16, 256, 0, s>>>(u, a.table, mix, pos);
    score<<<512, 128, 0, s>>>(u, a.table, pos);
    if (large)
        parallel_select::run(1, 0, u->scores, pos, u->ids, &u->scratch, s);
    else
        nano_index::select<512><<<1, 512, 0, s>>>(u->scores, 0, 0, pos, u->ids);
    nano_attention::Args args = {u->query,   nullptr,    u->ids, 0,   4096,
                                 u->context, u->partial, u->lse, pos, a.table};
    nano_attention::attend<<<dim3(1, 128), 128, 0, s>>>(args);
    nano_attention::reduce_splits<<<16, 256, 0, s>>>(args, 128);
    unpack<<<16, 256, 0, s>>>(u->context, y);
}
} // namespace nano_decode
