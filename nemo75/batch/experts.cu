// SM75 MXFP4 grouped GEMM. One warp processes M routes by N columns.
// For each K32 group, the same permutation is applied to both operands:
// (0,1,8,9,16,17,24,25), (2,3,...), ... . No shared memory transpose.
#include <cuda_fp16.h>
#include "../decode/exponents.cuh"
#include <cuda_runtime.h>
#include <stdint.h>
using U = unsigned char;
constexpr int L = 768, H = 2048, E = 512, T = 10, BYTES = H * L / 2;
struct Bank {
    const U *host, *gpu, *scale;
    const int *slot;
};
__device__ __forceinline__ void mma(float *c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}
// Encode E2M1 as signed FP16 with exponent offset -14 (including subnormals).
__device__ __forceinline__ unsigned pair4(unsigned x, half2 scale) {
    unsigned z = (x & 15) | ((x & 240) << 12);
    unsigned bits = ((z & 0x00070007) << 9) | ((z & 0x00080008) << 12);
    half2 y = __hmul2(*reinterpret_cast<half2 *>(&bits), scale);
    return *reinterpret_cast<unsigned *>(&y);
}
__device__ __forceinline__ uint4 expand4(unsigned x, int s) {
    unsigned p = (unsigned)max(0, s - 98) * 0x04000400u;
    half2 scale = *reinterpret_cast<half2 *>(&p);
    return {pair4(x, scale), pair4(x >> 8, scale), pair4(x >> 16, scale), pair4(x >> 24, scale)};
}
__device__ float act(float x) {
    float t = 16.f * tanhf(fmaxf(0.f, x) * 0.0625f);
    return t * t;
}
struct Tile {
    int id, start, count;
};
template <int M>
__global__ void prepare(const int *offsets, Tile *tiles, const int *slots, int filter) {
    // Each CTA covers a contiguous interval of tiles; padded CTAs exit early.
    __shared__ int starts[E];
    int e = threadIdx.x;
    int count = offsets[e + 1] - offsets[e];
    if (filter >= 4) {
        int lo = (filter >> 2) & 1023, hi = filter >> 12;
        if (slots[e] >= 0 || e < lo || e >= hi)
            count = 0;
    }
    int n = (count + M - 1) / M;
    int v = n;
    for (int i = 1; i < 32; i *= 2) {
        int w = __shfl_up_sync(~0u, v, i);
        if ((e & 31) >= i)
            v += w;
    }
    if ((e & 31) == 31)
        starts[e / 32] = v;
    __syncthreads();
    int start = v - n;
    for (int j = 0; j < e / 32; j++)
        start += starts[j];
    if (e == 511)
        tiles[0] = {start + n, 0, 0};
    for (int i = 0; i < n; i++)
        tiles[start + i + 1] = {e, offsets[e] + i * M, min(M, count - i * M)};
}

template <int M, int N, bool down>
__global__ void gemm(Bank bank, const Tile *tiles, const int *order, const half *in, void *out,
                     int filter) {
    constexpr int K = down ? H : L, C = down ? L : H;
    int t = blockIdx.y;
    if (t >= tiles[0].id)
        return;
    Tile job = tiles[t + 1];
    int id = job.id, slot = bank.slot[id];
    if ((filter == 1 && slot < 0) || (filter == 2 && slot >= 0))
        return;
    int lane = threadIdx.x & 31;
    int n = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * N;
    if (n >= C)
        return;
    const U *w = (slot < 0 ? bank.host + (-slot - 1) * 2 * BYTES
                           : resident_page(bank.gpu, slot, 2 * BYTES)) +
                 (down ? BYTES : 0);
    int scale_start = id * (2 * BYTES / 16) + (down ? BYTES / 16 : 0);
    int r[M / 8];
    float sum[M / 16][N / 8][4] = {};
#pragma unroll
    for (int i = 0; i < M / 8; i++) {
        int row = min(i * 8 + lane / 4, job.count - 1) + job.start;
        r[i] = (down ? row : order[row] / T) * K;
    }
    int k0 = lane % 4 * 8;
#pragma unroll 1
    for (int k = 0; k < K; k += 32) {
        uint4 a[M / 8], b[N / 8];
#pragma unroll
        for (int i = 0; i < M / 8; i++)
            a[i] = *reinterpret_cast<const uint4 *>(in + r[i] + k + k0);
#pragma unroll
        for (int j = 0; j < N / 8; j++) {
            int c = n + 8 * j + lane / 4;
            int s = exponent_at(bank.scale, scale_start + c * (K / 32) + k / 32);
            unsigned x = *reinterpret_cast<const unsigned *>(w + (c * K + k + k0) / 2);
            b[j] = expand4(x, s);
        }
#pragma unroll
        for (int k8 = 0; k8 < 4; k8++)
#pragma unroll
            for (int i = 0; i < M / 16; i++)
#pragma unroll
                for (int j = 0; j < N / 8; j++)
                    mma(sum[i][j], reinterpret_cast<unsigned *>(&a[2 * i])[k8],
                        reinterpret_cast<unsigned *>(&a[2 * i + 1])[k8],
                        reinterpret_cast<unsigned *>(&b[j])[k8]);
    }
#pragma unroll
    for (int i = 0; i < M / 8; i++) {
        int row = i * 8 + lane / 4;
        if (row >= job.count)
            continue;
#pragma unroll
        for (int j = 0; j < N / 8; j++) {
            int p = (job.start + row) * C + n + 8 * j + 2 * (lane % 4);
            float *x = sum[i / 2][j] + 2 * (i % 2);
            if (down)
                *reinterpret_cast<float2 *>(static_cast<float *>(out) + p) = {x[0], x[1]};
            else
                *reinterpret_cast<half2 *>(static_cast<half *>(out) + p) =
                    __floats2half2_rn(act(x[0]), act(x[1]));
        }
    }
}
__global__ void combine(int rows, const int *inv, const float *prob, const float *src, float *dst) {
    int i = blockIdx.x, j = threadIdx.x;
    if (i >= rows)
        return;
    float4 a = {};
#pragma unroll
    for (int t = 0; t < T; t++) {
        int s = i * T + t;
        float4 v = reinterpret_cast<const float4 *>(src)[inv[s] * (L / 4) + j];
        float f = prob[s];
        a.x += f * v.x;
        a.y += f * v.y;
        a.z += f * v.z;
        a.w += f * v.w;
    }
    reinterpret_cast<float4 *>(dst)[i * (L / 4) + j] = a;
}
template <int M, int N>
void run(Bank b, int rows, const int *off, const int *order, const int *inv, const float *prob,
         const half *x, half *h, float *y, float *output, Tile *tiles, cudaStream_t stream,
         int filter) {
    constexpr int threads = 128;
    int cap = rows * T / M + E;
    if (filter != 2)
        prepare<M><<<1, E, 0, stream>>>(off, tiles, b.slot, filter);
    gemm<M, N, false>
        <<<dim3(H / (N * 4), cap), threads, 0, stream>>>(b, tiles, order, x, h, filter);
    gemm<M, N, true><<<dim3(L / (N * 4), cap), threads, 0, stream>>>(b, tiles, order, h, y, filter);
    if (filter == 0 || filter == 2 || (filter >> 12) == E)
        combine<<<rows, L / 4, 0, stream>>>(rows, inv, prob, y, output);
}
extern "C" int run_group(int mode, const Bank *bank, int rows, const int *off, const int *order,
                         const int *inv, const float *prob, const half *x, half *h, float *y,
                         float *output, Tile *tiles, int filter, cudaStream_t s) {
#define GO(M, N) run<M, N>(*bank, rows, off, order, inv, prob, x, h, y, output, tiles, s, filter)
    switch (mode) {
    case 0:
        GO(64, 32);
        break;
    case 1:
        GO(32, 32);
        break;
    case 2:
        GO(32, 64);
        break;
    case 3:
        GO(64, 64);
        break;
    case 4:
        GO(16, 32);
        break;
    default:
        return -1;
    }
    return int(cudaGetLastError());
}

// Read only nonresident weights with active rows, in large contiguous bursts.
template <int CTA> __global__ void fetch(Bank bank, const int *offsets, uint4 *cold) {
    // Leave SM resources to the independent attention stream while waiting on PCIe.
    constexpr int words = 2 * BYTES / 16;
    constexpr int rounds = words / (CTA * 128);
    int p = blockIdx.x * 128 + threadIdx.x;
    for (int e = 0; e < E; e++) {
        int slot = bank.slot[e];
        if (slot >= 0 || offsets[e] == offsets[e + 1])
            continue;
        const uint4 *src = reinterpret_cast<const uint4 *>(bank.host) + e * words;
        uint4 *dst = cold + (-slot - 1) * words;
#pragma unroll 6
        for (int k = 0; k < rounds; k++)
            dst[p + 128 * CTA * k] = src[p + 128 * CTA * k];
    }
}
extern "C" int fetch_active(const Bank *bank, const int *off, uint4 *cold, cudaStream_t s) {
    fetch<64><<<64, 128, 0, s>>>(*bank, off, cold);
    return int(cudaGetLastError());
}
// Alternative path for irregular cold pages: use the copy engine and keep
// both SM warp slots and L2 miss queues available for work in the main stream.
extern "C" int fetch_range(const Bank *bank, const int *offsets, const int *slots, U *cold,
                           int start, int end, cudaStream_t s) {
    for (int e = start; e < end; e++) {
        int pos = slots[e];
        if (pos >= 0 || offsets[e] == offsets[e + 1])
            continue;
        cudaError_t err = cudaMemcpyAsync(cold + (-pos - 1) * 2 * BYTES, bank->host + e * 2 * BYTES,
                                          2 * BYTES, cudaMemcpyHostToDevice, s);
        if (err != cudaSuccess)
            return int(err);
    }
    return 0;
}

extern "C" int fetch_dma(const Bank *bank, const int *offsets, const int *slots, U *cold,
                         cudaStream_t s) {
    return fetch_range(bank, offsets, slots, cold, 0, E, s);
}
