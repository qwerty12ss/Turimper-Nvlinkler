// Single-sequence, text-only NemoChonk Nano. Each GPU owns half of every
// expert's intermediate width. The residual changes owner only once.
#include <cmath>
#include "decode/exponents.cuh"
#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>
using U = unsigned char;
constexpr int D = 3072, L = 768, H = 2048, T = 10, E = 512, V = 262144, MAXCTX = 2048;
constexpr int BYTES = H * L / 2;
#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t e = (x);                                                                       \
        if (e != cudaSuccess)                                                                      \
            throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e));              \
    } while (0)
static std::string err;
#define GUARD                                                                                      \
    catch (const std::exception &e) {                                                              \
        err = e.what();                                                                            \
        return err.c_str();                                                                        \
    }                                                                                              \
    return nullptr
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
    float x = sum((i & 31) < (blockDim.x >> 5) ? buf[i & 31] : 0.f);
    __syncthreads();
    return x;
}
__device__ float act(float x) {
    float t = 16.f * tanhf(fmaxf(0.f, x) * 0.0625f);
    return t * t;
}
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ float silu(float x) { return x * sig(x); }

template <int K, bool activate = false, bool transpose = false>
__global__ void mat(const half *__restrict__ a, const float *__restrict__ x, float *y) {
    int r = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    float s = 0;
#pragma unroll 2
    for (int j = l * 8; j < K; j += 256) {
        uint4 w = *reinterpret_cast<const uint4 *>(a + r * K + j);
        float4 z0 = *reinterpret_cast<const float4 *>(x + j);
        float4 z1 = *reinterpret_cast<const float4 *>(x + j + 4);
        const float in[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
        const half2 *h = reinterpret_cast<const half2 *>(&w);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float2 f = __half22float2(h[i]);
            s = fmaf(f.x, in[i * 2], s);
            s = fmaf(f.y, in[i * 2 + 1], s);
        }
    }
    s = sum(s);
    if (!l)
        y[transpose ? (r % 32) * (L / 32) + r / 32 : r] = activate ? act(s) : s;
}
__global__ void embed(const half *w, const int *token, float *streams) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x = __half2float(w[size_t(*token) * D + i]);
    streams[i] = streams[i + D] = streams[i + 2 * D] = x;
}
__global__ void readwide(const float *streams, const float *coeff, const float *norm, float *out,
                         float *peer = nullptr) {
    streams += blockIdx.x * 3 * D;
    out += blockIdx.x * D;
    float z[6], s = 0.f;
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int i = j * 512 + threadIdx.x;
        z[j] = streams[i] * coeff[0] + streams[i + D] * coeff[1] + streams[i + 2 * D] * coeff[2];
        s += z[j] * z[j];
    }
    float inv = rsqrtf(reduce(s) / D + 1e-5f);
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int i = j * 512 + threadIdx.x;
        out[i] = z[j] * inv * norm[i];
        if (peer)
            peer[blockIdx.x * D + i] = out[i];
    }
}
__global__ void writewide(float *streams, const float *coeff, const float *a, const float *b,
                          const float *extra = nullptr) {
    streams += blockIdx.y * 3 * D;
    a += blockIdx.y * D;
    if (b)
        b += blockIdx.y * D;
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    float v = extra ? a[i] + extra[blockIdx.y * D + i] : a[i];
    float x = v + (b ? b[i] : 0.f);
    for (int j = 0; j < 3; j++)
        streams[j * D + i] = streams[j * D + i] * coeff[6 + j] + x * coeff[3 + j];
}
// Causal depthwise kernel with three previous inputs and the current input.
__global__ void conv(const float *src, const float *filt, float *prev, float *dst) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float3 h = reinterpret_cast<float3 *>(prev)[i];
    float4 w = reinterpret_cast<const float4 *>(filt)[i];
    float u = src[i];
    reinterpret_cast<float3 *>(prev)[i] = {h.y, h.z, u};
    dst[i] = silu(h.x * w.x + h.y * w.y + h.z * w.z + u * w.w);
}
__global__ void l2(float *src) {
    src += blockIdx.y * 16896;
    int i = blockIdx.x * 128 + threadIdx.x;
    float x = src[i];
    src[i] = x * rsqrtf(reduce(x * x) + 1.e-6f);
}
// One warp per value channel keeps its 128-element state in registers.
// Decay applies once per token; q reads the state after all three writes.
__global__ void delta(const float *qkv, const float *proj, const float *params, float *state,
                      float *y) {
    int lane = threadIdx.x % 32, v = blockIdx.x * 4 + threadIdx.x / 32, h = v / 64;
    float x = proj[h] + params[h + 24];
    float d = expf(-params[h] * (x > 20.f ? x : log1pf(expf(x))));
    float4 z = reinterpret_cast<float4 *>(state + v * 128)[lane];
    z.x *= d;
    z.y *= d;
    z.z *= d;
    z.w *= d;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        float4 k = reinterpret_cast<const float4 *>(qkv + 3072 + (h * 3 + j) * 128)[lane];
        float dot = sum(z.x * k.x + z.y * k.y + z.z * k.z + z.w * k.w);
        float b = sig(proj[24 + h * 3 + j]) * (qkv[12288 + (h * 3 + j) * 64 + v % 64] - dot);
        z.x += b * k.x;
        z.y += b * k.y;
        z.z += b * k.z;
        z.w += b * k.w;
    }
    reinterpret_cast<float4 *>(state + v * 128)[lane] = z;
    float4 q = reinterpret_cast<const float4 *>(qkv + h * 128)[lane];
    float a = sum(z.x * q.x + z.y * q.y + z.z * q.z + z.w * q.w);
    if (!lane)
        y[v] = a * 0.08838834765f;
}
__global__ void gate_norm(float *out, const float *gate, const float *norm, float *peer = nullptr) {
    out += blockIdx.y * 1536;
    gate += blockIdx.y * 18528;
    int i = 64 * blockIdx.x + threadIdx.x;
    float x = out[i] * silu(gate[i]);
    out[i] = x * rsqrtf(reduce(x * x) / 64.f + 1e-5f) * norm[i];
    if (peer)
        peer[blockIdx.y * 1536 + i] = out[i];
}
// With <=2048 visible positions DSA selects the entire causal prefix.
__global__ void append_kv(float *kv, const float *in, const int *pos) {
    int i = threadIdx.x;
    kv[*pos * 512 + i] = in[i];
}
__global__ void mqa(const float *q, const float *kv, const int *pos, float *out) {
    __shared__ float scores[MAXCTX];
    int h = blockIdx.x, t = threadIdx.x, n = *pos + 1;
    float m = -INFINITY;
    for (int row = t / 32; row < n; row += 8) {
        float s = 0;
#pragma unroll
        for (int i = t % 32; i < 256; i += 32)
            s += q[h * 256 + i] * kv[row * 512 + i];
        s = sum(s) * 0.0625f;
        if (t % 32 == 0)
            scores[row] = s;
        m = fmaxf(m, s);
    }
    __shared__ float mm[8];
    if (!(t & 31))
        mm[t >> 5] = m;
    __syncthreads();
    for (int j = 0; j < 8; j++)
        m = fmaxf(m, mm[j]);
    float den = 0;
    for (int j = t; j < n; j += 256) {
        float u = expf(scores[j] - m);
        scores[j] = u;
        den += u;
    }
    den = reduce(den);
    float y = 0;
    for (int j = 0; j < n; j++)
        y += scores[j] * kv[j * 512 + 256 + t];
    out[h * 256 + t] = y / den;
}
struct Route {
    float x[L], weights[T];
    int ids[T];
};
__device__ void best(float &val, int &idx) {
    for (int i = 16; i; i /= 2) {
        float v = __shfl_xor_sync(0xffffffff, val, i);
        int j = __shfl_xor_sync(0xffffffff, idx, i);
        if (v > val || (v == val && j < idx)) {
            val = v;
            idx = j;
        }
    }
}
__global__ void route(const float *logits, const float *bias, Route *r, int *hist) {
    logits += blockIdx.x * E;
    r += blockIdx.x;
    int t = threadIdx.x;
    float p = sig(logits[t]), v = p + bias[t];
    __shared__ float vals[16], w[T];
    __shared__ int ids[16], chosen;
    for (int i = 0; i < T; i++) {
        int j = t;
        float x = v;
        best(x, j);
        if (!(t & 31)) {
            vals[t / 32] = x;
            ids[t / 32] = j;
        }
        __syncthreads();
        if (t < 32) {
            x = t < 16 ? vals[t] : -INFINITY;
            j = t < 16 ? ids[t] : E;
            best(x, j);
            if (!t) {
                chosen = j;
                r->ids[i] = j;
                atomicAdd(hist + j, 1);
            }
        }
        __syncthreads();
        if (t == chosen) {
            w[i] = p;
            v = -INFINITY;
        }
        __syncthreads();
    }
    if (t < T) {
        float s = 0;
        for (int j = 0; j < T; j++)
            s += w[j];
        r->weights[t] = w[t] * 3.16f / fmaxf(s, 1e-20f);
    }
}
struct Bank {
    const U *host, *gpu, *scale;
    const int *slot;
};
// E2M1 in low-nibble-first order. The E8M0 multiplier covers 32 values.
__device__ float fp4(unsigned int u) {
    unsigned n = (0xc8643210u >> ((u & 7) * 4)) & 15;
    float x = __uint2float_rn(n) * 0.5f;
    return __uint_as_float(__float_as_uint(x) ^ ((u & 8) << 28));
}
template <bool down, bool packed = true>
__global__ void expert(Bank bank, const Route *route, const float *tmp, float *out) {
    int seq = blockIdx.z;
    route += seq;
    if (down)
        tmp += seq * T * H;
    out += seq * T * (down ? L : H);
    constexpr int K = down ? H : L, N = down ? L : H;
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, which = blockIdx.y;
    int id = route->ids[which], slot = bank.slot[id];
    const U *w =
        (slot < 0 ? bank.host + id * 2 * BYTES : resident_page(bank.gpu, slot, 2 * BYTES)) +
        (down ? BYTES : 0) + row * (K / 2);
    int scale_start = id * (2 * BYTES / 16) + (down ? BYTES / 16 : 0) + row * (K / 32);
    const float *x = down ? tmp + which * H : route->x;
    float acc = 0;
#pragma unroll
    for (int g = lane; g < K / 32; g += 32) {
        uint4 a = reinterpret_cast<const uint4 *>(w)[g];
        float scale = __uint_as_float(exponent_at(bank.scale, scale_start + g) << 23);
        float partial = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            unsigned u = reinterpret_cast<unsigned *>(&a)[j];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                partial = fmaf(fp4(u), x[packed ? (j * 8 + i) * (K / 32) + g : g * 32 + j * 8 + i],
                               partial);
                u >>= 4;
            }
        }
        acc += partial * scale;
    }
    acc = sum(acc);
    if (!lane)
        out[which * N + ((down || !packed) ? row : (row % 32) * (N / 32) + row / 32)] =
            down ? acc * route->weights[which] : act(acc);
}
__global__ void merge(const float *lo, const float *hi, const float *norm, float *x) {
    lo += blockIdx.x * T * L;
    hi += blockIdx.x * T * L;
    x += blockIdx.x * L;
    int i = threadIdx.x;
    float s = 0;
    for (int t = 0; t < T; t++)
        s += lo[t * L + i] + hi[t * L + i];
    x[i] = s * rsqrtf(reduce(s * s) / L + 1e-5f) * norm[i];
}
__global__ void addpos(int *pos) { (*pos)++; }
struct Layer {
    const float *ar, *an, *fr, *fn, *sr, *sn;
    const half *qkv, *o;
    const float *filt, *decay, *on;
    const half *w1, *w2, *router, *down, *up;
    const float *bias, *ln;
    float *cache, *rec;
    int *hist;
    Bank bank[2];
};
struct Work {
    float wide[3 * D], x[D], mix[19000], convolved[16896], y[4096], a[D], hidden[12288], b[D], c[D],
        logits[E];
    Route input;
    float scores[V / 2];
    float tmp[T * H], partial[T * L], other[T * L];
    int pos;
};
#include "batch/decode.cuh"
#ifndef DRAFT_ONLY
struct Entry {
    int rank;
    Layer layer;
    IndexLayer index;
};
static std::vector<Entry> layers;
static cudaStream_t main_s[2], side_s[2];
static cudaEvent_t fork_ev[2], end_ev[2], handoff[2];
static Work *work[2];
static cudaGraphExec_t graphs[3];
static const half *embedding, *head0, *head1;
static const float *final_r, *final_n;
static const int *token;
static float *logits;
static void use(int d) { CK(cudaSetDevice(d)); }
namespace verify75 {
static bool try_policy(Bank, int, int, Work *, cudaStream_t);
}
static void run_expert(Bank bank, int layer, int d, Work *w, cudaStream_t s) {
    if (verify75::try_policy(bank, layer, d, w, s))
        return;
    expert<false><<<dim3(H / 4, T), 128, 0, s>>>(bank, &w->input, nullptr, w->tmp);
    expert<true><<<dim3(L / 4, T), 128, 0, s>>>(bank, &w->input, w->tmp, w->partial);
}
// P2P stores use peer-mapped addresses. The fork/join events protect
// the two fixed buffers on both devices, also during graph replay.
__global__ void send_words(void *dst, const void *src, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n)
        static_cast<unsigned *>(dst)[t] = static_cast<const unsigned *>(src)[t];
}
#include "decode/packed_gemv.cuh"
#include "decode/single.cuh"
#include "decode/matw.cuh"
#include "decode/ff.cuh"
static void dispatch(bool output, bool overlap, bool large = false) {
    use(0);
    embed<<<12, 256, 0, main_s[0]>>>(embedding, token, work[0]->wide);
    int last = 0;
    for (const Entry &e : layers) {
        const Layer &a = e.layer;
        Dual z = remote[&e - layers.data()];
        int d = e.rank, r = d ^ 1;
        Work *w = work[d], *other = work[r];
        auto s = main_s[d], local = side_s[d], peer = side_s[r];
        if (last != d) {
            CK(cudaEventRecord(handoff[last], main_s[last]));
            use(d);
            CK(cudaStreamWaitEvent(s, handoff[last]));
            send_words<<<36, 256, 0, s>>>(w->wide, other->wide, 3 * D);
            last = d;
        }
        auto start = [&]() {
            CK(cudaEventRecord(fork_ev[d], s));
            CK(cudaStreamWaitEvent(local, fork_ev[d]));
            run_expert(a.bank[d], &e - layers.data(), d, w, local);
            use(r);
            CK(cudaStreamWaitEvent(peer, fork_ev[d]));
            send_words<<<4, 256, 0, peer>>>(&other->input, &w->input, sizeof(Route) / 4);
            run_expert(a.bank[r], &e - layers.data(), r, other, peer);
            send_words<<<30, 256, 0, peer>>>(w->other, other->partial, T * L);
            CK(cudaEventRecord(end_ev[r], peer));
            use(d);
            CK(cudaEventRecord(end_ev[d], local));
        };
        if (a.router) {
            readwide<<<1, 512, 0, s>>>(w->wide, a.sr, a.sn, w->x);
            mat<D><<<E / 4, 128, 0, s>>>(a.router, w->x, w->logits);
            route<<<1, E, 0, s>>>(w->logits, a.bias, &w->input, a.hist);
            mat<D, false, true><<<L / 4, 128, 0, s>>>(a.down, w->x, w->input.x);
            if (overlap)
                start();
        }
        if (a.ar) {
            readwide<<<1, 512, 0, s>>>(w->wide, a.ar, a.an, w->x);
            if (a.filt) {
                single<D, (16896 + 1536 + 96)>(d, a.qkv, z.qkv, w->x, w->mix);
                conv<<<132, 128, 0, s>>>(w->mix, a.filt, a.cache, w->convolved);
                l2<<<96, 128, 0, s>>>(w->convolved);
                delta<<<384, 128, 0, s>>>(w->convolved, w->mix + 18432, a.decay, a.rec, w->y);
                gate_norm<<<24, 64, 0, s>>>(w->y, w->mix + 16896, a.on);
                single<1536, D>(d, a.o, z.o, w->y, w->a);
            } else {
                single<D, 4608>(d, a.qkv, z.qkv, w->x, w->mix);
                if (e.index.table) {
                    nano_decode::apply(e.index, w->x, w->mix, &w->pos, w->y, d, s, large);
                } else {
                    append_kv<<<1, 512, 0, s>>>(a.cache, w->mix + 4096, &w->pos);
                    mqa<<<16, 256, 0, s>>>(w->mix, a.cache, &w->pos, w->y);
                }
                single<4096, D>(d, a.o, z.o, w->y, w->a);
            }
            writewide<<<12, 256, 0, s>>>(w->wide, a.ar, w->a, nullptr);
        }
        if (a.fr) {
            readwide<<<1, 512, 0, s>>>(w->wide, a.fr, a.fn, w->x);
            if (a.router) {
                if (striped)
                    ff<1, 4096>(d, a, z, w, other);
                else {
                    single<D, 4096, true>(d, a.w1, z.w1, w->x, w->hidden);
                    single<4096, D>(d, a.w2, z.w2, w->hidden, w->b);
                }
                if (!overlap)
                    start();
                CK(cudaStreamWaitEvent(s, end_ev[r]));
                CK(cudaStreamWaitEvent(s, end_ev[d]));
                merge<<<1, L, 0, s>>>(w->partial, w->other, a.ln, w->x);
                mat<L><<<D / 4, 128, 0, s>>>(a.up, w->x, w->c);
            } else {
                if (striped)
                    ff<1, 12288>(d, a, z, w, other);
                else {
                    single<D, 12288, true>(d, a.w1, z.w1, w->x, w->hidden);
                    single<12288, D>(d, a.w2, z.w2, w->hidden, w->b);
                }
            }
            writewide<<<12, 256, 0, s>>>(w->wide, a.fr, w->b, a.router ? w->c : nullptr,
                                         striped ? w->a : nullptr);
        }
    }
    if (output) {
        readwide<<<1, 512, 0, main_s[1]>>>(work[1]->wide, final_r, final_n, work[1]->x);
        // Vocabulary parallelism. Keep all logits, including for equivalence tests.
        CK(cudaEventRecord(fork_ev[1], main_s[1]));
        if (compact75::flags & 16)
            compact75::run<1, D>(V / 2, main_s[1], head1, work[1]->x, logits + V / 2, V);
        else
            mat<D><<<V / 8, 128, 0, main_s[1]>>>(head1, work[1]->x, logits + V / 2);
        use(0);
        CK(cudaStreamWaitEvent(side_s[0], fork_ev[1]));
        send_words<<<12, 256, 0, side_s[0]>>>(work[0]->x, work[1]->x, D);
        if (compact75::flags & 16)
            compact75::run<1, D>(V / 2, side_s[0], head0, work[0]->x, work[0]->scores, V / 2);
        else
            mat<D><<<V / 8, 128, 0, side_s[0]>>>(head0, work[0]->x, work[0]->scores);
        send_words<<<V / 512, 256, 0, side_s[0]>>>(logits, work[0]->scores, V / 2);
        CK(cudaEventRecord(end_ev[0], side_s[0]));
        use(1);
        CK(cudaStreamWaitEvent(main_s[1], end_ev[0]));
    }
    addpos<<<1, 1, 0, main_s[1]>>>(&work[1]->pos);
    CK(cudaEventRecord(handoff[1], main_s[1]));
    use(0);
    CK(cudaStreamWaitEvent(main_s[0], handoff[1]));
    addpos<<<1, 1, 0, main_s[0]>>>(&work[0]->pos);
    CK(cudaGetLastError());
}
extern "C" const char *init(const half *emb, const half *out0, const half *out1, const float *fr,
                            const float *fn, const int *tok, float *logit) {
    try {
        embedding = emb;
        head0 = out0;
        head1 = out1;
        final_r = fr;
        final_n = fn;
        token = tok;
        logits = logit;
        for (int d = 0; d < 2; d++) {
            use(d);
            int ok = 0;
            CK(cudaDeviceCanAccessPeer(&ok, d, 1 - d));
            if (!ok)
                throw std::runtime_error("No bidirectional P2P");
            auto ret = cudaDeviceEnablePeerAccess(1 - d, 0);
            if (ret == cudaErrorPeerAccessAlreadyEnabled)
                cudaGetLastError();
            else
                CK(ret);
            CK(cudaStreamCreateWithFlags(&main_s[d], cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&side_s[d], cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&fork_ev[d], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&end_ev[d], cudaEventDisableTiming));
            CK(cudaMalloc(&work[d], sizeof(Work)));
            CK(cudaMemset(work[d], 0, sizeof(Work)));
            CK(cudaDeviceSynchronize());
        }
        for (int d = 0; d < 2; d++) {
            use(d);
            CK(cudaEventCreateWithFlags(&handoff[d], cudaEventDisableTiming));
        }
    }
    GUARD;
}
extern "C" const char *push(int d, const void *ptrs, size_t len) {
    try {
        if (len != sizeof(Layer))
            throw std::runtime_error("bad ABI");
        Entry entry{};
        entry.rank = d;
        memcpy(&entry.layer, ptrs, len);
        layers.push_back(entry);
    }
    GUARD;
}
extern "C" const char *set_index(int idx, const void *ptrs, size_t len) {
    try {
        if (idx < 0 || idx >= int(layers.size()) || len != sizeof(IndexLayer))
            throw std::runtime_error("bad index ABI");
        Entry &e = layers[idx];
        use(e.rank);
        memcpy(&e.index, ptrs, len);
        const int rank = e.rank;
        if (!nano_decode::temp[rank])
            CK(cudaMalloc(&nano_decode::temp[rank], sizeof(nano_decode::Temp)));
    }
    GUARD;
}
extern "C" const char *reset() {
    try {
        for (int d = 0; d < 2; d++) {
            use(d);
            CK(cudaDeviceSynchronize());
            CK(cudaMemset(&work[d]->pos, 0, sizeof(int)));
            CK(cudaDeviceSynchronize());
        }
    }
    GUARD;
}
extern "C" const char *capture(int overlap) {
    try {
        use(0);
        for (int k = 0; k < 3; k++) {
            if (graphs[k]) {
                CK(cudaGraphExecDestroy(graphs[k]));
                graphs[k] = nullptr;
            }
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(main_s[0], cudaStreamCaptureModeThreadLocal));
            dispatch(k, overlap, k == 2);
            CK(cudaStreamEndCapture(main_s[0], &g));
            CK(cudaGraphInstantiate(&graphs[k], g, 0));
            CK(cudaGraphDestroy(g));
        }
    }
    GUARD;
}
extern "C" const char *step(int output, int graph, int overlap) {
    try {
        use(0);
        if (graph) {
            CK(cudaGraphLaunch(graphs[output], main_s[0]));
        } else
            dispatch(output, overlap, output == 2);
        CK(cudaStreamSynchronize(main_s[0]));
    }
    GUARD;
}
extern "C" const char *test_expert(const Bank *bank, Route *route_input, float *tmp, float *out) {
    try {
        expert<false><<<dim3(H / 4, T), 128>>>(*bank, route_input, nullptr, tmp);
        expert<true><<<dim3(L / 4, T), 128>>>(*bank, route_input, tmp, out);
        CK(cudaDeviceSynchronize());
    }
    GUARD;
}
extern "C" int max_positions() { return parallel_select::N; }
extern "C" const char *restore(int pos) {
    try {
        if (pos < 0 || pos > parallel_select::N)
            throw std::runtime_error("invalid prefix length");
        for (int d = 0; d < 2; d++) {
            use(d);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(&work[d]->pos, &pos, sizeof(int), cudaMemcpyHostToDevice));
        }
    }
    GUARD;
}
// Time both projections together, including the selected memory path.
extern "C" const char *time_expert(const Bank *bank, Route *route_input, float *tmp, float *out,
                                   int n, float *ms, int packed) {
    try {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        for (int i = 0; i < n; i++) {
            if (packed) {
                expert<false><<<dim3(H / 4, T), 128>>>(*bank, route_input, nullptr, tmp);
                expert<true><<<dim3(L / 4, T), 128>>>(*bank, route_input, tmp, out);
            } else {
                expert<false, false><<<dim3(H / 4, T), 128>>>(*bank, route_input, nullptr, tmp);
                expert<true, false><<<dim3(L / 4, T), 128>>>(*bank, route_input, tmp, out);
            }
        }
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(ms, a, b));
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
    }
    GUARD;
}
extern "C" const char *time_dense(const half *w, const float *x, float *y, int rows, int n,
                                  float *ms) {
    try {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        for (int i = 0; i < n; i++)
            mat<D><<<rows / 4, 128>>>(w, x, y);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(ms, a, b));
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
    }
    GUARD;
}

// Intermediate recurrent checkpoints may be taken without a vocabulary
// projection. MTP still needs the normalized final state at the boundary.
extern "C" const char *read_current(float *dst) {
    try {
        use(1);
        readwide<<<1, 512, 0, main_s[1]>>>(work[1]->wide, final_r, final_n, dst);
        CK(cudaStreamSynchronize(main_s[1]));
        use(0);
    }
    GUARD;
}
#include "decode/multiscore.cuh"
#include "decode/window.cuh"

namespace verify75 {
static bool try_policy(Bank b, int layer, int d, Work *w, cudaStream_t s) {
    if (!policies[layer][d].score)
        return false;
    adaptive(b, layer, d, &w->input, w->tmp, w->partial, 1, s);
    return true;
}
} // namespace verify75
#endif
