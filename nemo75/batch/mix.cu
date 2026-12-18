// Batched projections are done by cuBLAS. Keep the recurrent GDP state in
// registers across time, with identical decay/write/read order to sm75.cu.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
constexpr int D = 3072, F = 16896, P = 18528;
__device__ float sum(float v) {
    for (int i = 16; i; i /= 2)
        v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}
__device__ float reduce(float v) {
    __shared__ float buf[32];
    int i = threadIdx.x;
    v = sum(v);
    if (!(i & 31))
        buf[i >> 5] = v;
    __syncthreads();
    return sum((i & 31) < (blockDim.x >> 5) ? buf[i & 31] : 0.f);
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sig(x); }

__global__ void readwide(const float *stream, const float *r, const float *w, half *out) {
    stream += blockIdx.x * 3 * D;
    out += blockIdx.x * D;
    float s = 0, z[6];
#pragma unroll
    for (int k = 0; k < 6; k++) {
        int i = threadIdx.x + k * 512;
        z[k] = stream[i] * r[0] + stream[i + D] * r[1] + stream[i + 2 * D] * r[2];
        s += z[k] * z[k];
    }
    float inv = rsqrtf(reduce(s) / D + 1e-5f);
#pragma unroll
    for (int k = 0; k < 6; k++) {
        int i = threadIdx.x + k * 512;
        out[i] = __float2half(z[k] * inv * w[i]);
    }
}
__global__ void writewide(float *stream, const float *r, const float *a, const float *b) {
    int i = threadIdx.x + 256 * blockIdx.x;
    int j = blockIdx.y * D + i;
    float x = a[j] + (b ? b[j] : 0.f);
    stream += blockIdx.y * 3 * D + i;
#pragma unroll
    for (int u = 0; u < 3; u++)
        stream[u * D] = stream[u * D] * r[6 + u] + x * r[3 + u];
}
extern "C" int batch_read(int rows, const float *stream, const float *r, const float *w, half *out,
                          cudaStream_t s) {
    readwide<<<rows, 512, 0, s>>>(stream, r, w, out);
    return int(cudaGetLastError());
}
extern "C" int batch_write(int rows, float *stream, const float *r, const float *a, const float *b,
                           cudaStream_t s) {
    writewide<<<dim3(12, rows), 256, 0, s>>>(stream, r, a, b);
    return int(cudaGetLastError());
}
__device__ float prior(const float *src, const float *hist, int i, int t) {
    return t < 0 ? hist[3 * i + t + 3] : src[P * t + i];
}
__global__ void convolve(const float *src, const float4 *w, const float *hist, float *qkv) {
    int i = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    float4 coeff = w[i];
    float v = silu(prior(src, hist, i, t - 3) * coeff.x + prior(src, hist, i, t - 2) * coeff.y +
                   prior(src, hist, i, t - 1) * coeff.z + src[t * P + i] * coeff.w);
    if (i < 12288)
        v *= rsqrtf(reduce(v * v) + 1e-6f);
    qkv[t * F + i] = v;
}
__global__ void roll(const float *src, float *hist, int rows) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float3 h = {prior(src, hist, i, rows - 3), prior(src, hist, i, rows - 2),
                prior(src, hist, i, rows - 1)};
    reinterpret_cast<float3 *>(hist)[i] = h;
}
__global__ void recurrence(int rows, const float4 *qkv, const float *mix, const float *params,
                           float4 *state, float *y) {
    int v = blockIdx.x * 4 + threadIdx.x / 32, h = v / 64, lane = threadIdx.x % 32;
    float4 z = state[v * 32 + lane];
    const float A = params[h], dt = params[h + 24];
    for (int t = 0; t < rows; t++) {
        const float *p = mix + t * P + 18432;
        const float *src = reinterpret_cast<const float *>(qkv + t * (F / 4));
        float a = p[h] + dt;
        float g = expf(-A * (a > 20.f ? a : log1pf(expf(a))));
        float4 q = qkv[t * (F / 4) + h * 32 + lane];
        z.x *= g;
        z.y *= g;
        z.z *= g;
        z.w *= g;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float4 k = qkv[t * (F / 4) + 768 + (h * 3 + j) * 32 + lane];
            float val = src[12288 + (h * 3 + j) * 64 + v % 64];
            float beta = sig(p[24 + h * 3 + j]);
            float dot = sum(z.x * k.x + z.y * k.y + z.z * k.z + z.w * k.w);
            float b = beta * (val - dot);
            z.x += b * k.x;
            z.y += b * k.y;
            z.z += b * k.z;
            z.w += b * k.w;
        }
        float ans = sum(z.x * q.x + z.y * q.y + z.z * q.z + z.w * q.w);
        if (lane == 0)
            y[t * 1536 + v] = ans * 0.08838834765f;
    }
    state[v * 32 + lane] = z;
}
__global__ void normalize(const float *y, const float *mix, const float *norm, half *out) {
    int t = blockIdx.y, i = blockIdx.x * 64 + threadIdx.x;
    float v = y[t * 1536 + i] * silu(mix[t * P + 16896 + i]);
    out[t * 1536 + i] = __float2half(v * rsqrtf(reduce(v * v) / 64.f + 1e-5f) * norm[i]);
}
extern "C" int gdp(int rows, const float *mix, const float4 *conv, const float *decay,
                   const float *norm, float *history, float4 *rec, float *qkv, float *tmp,
                   half *out, cudaStream_t s) {
    convolve<<<dim3(132, rows), 128, 0, s>>>(mix, conv, history, qkv);
    roll<<<132, 128, 0, s>>>(mix, history, rows);
    recurrence<<<384, 128, 0, s>>>(rows, reinterpret_cast<float4 *>(qkv), mix, decay, rec, tmp);
    normalize<<<dim3(24, rows), 64, 0, s>>>(tmp, mix, norm, out);
    return int(cudaGetLastError());
}
__global__ void squared(const float *src, half *dst) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float t = 16.f * tanhf(fmaxf(0.f, src[i]) * 0.0625f);
    dst[i] = __float2half(t * t);
}
extern "C" int activation(int n, const float *src, half *dst, cudaStream_t s) {
    squared<<<n / 256, 256, 0, s>>>(src, dst);
    return int(cudaGetLastError());
}
__global__ void merge(const float *a, const float *b, const float *ln, half *result) {
    int i = threadIdx.x + 768 * blockIdx.x;
    float x = a[i] + b[i];
    result[i] = __float2half(x * rsqrtf(reduce(x * x) / 768 + 1.e-5f) * ln[threadIdx.x]);
}
extern "C" int combine(int n, const float *a, const float *b, const float *ln, half *result,
                       cudaStream_t s) {
    merge<<<n, 768, 0, s>>>(a, b, ln, result);
    return int(cudaGetLastError());
}
