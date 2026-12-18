// Verify a linear draft with a single read of each dense weight. Device state
// is committed only at the selected prefix, after comparing all predictions.
#pragma once
namespace verify75 {
constexpr int WMAX = 6, CV = 16896, REC = 24 * 64 * 128, STATE = 3 * CV + REC;
struct alignas(16) Buffer {
    float wide[WMAX * 3 * D], x[WMAX * D], mix[WMAX * 18528], qkv[WMAX * CV], y[WMAX * 4096];
    float a[WMAX * D], b[WMAX * D], c[WMAX * D], hidden[WMAX * 12288], gate[WMAX * E];
    Route input[WMAX];
    float tmp[WMAX * T * H], partial[WMAX * T * L], other[WMAX * T * L], latent[WMAX * L];
    float head[WMAX * V / 2];
    int pos[WMAX];
};
static Buffer *buf[2];
static float *states[2];
static int *in;
static float *out, *aux;
static cudaGraphExec_t windows[3 * (WMAX + 1)];
static int capacity;
template <int W>
__global__ void shortcut(const half *gate, const half *down, const float *x, float *y, Route *out) {
    int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r < E)
        rows<W, D>(gate, x, y, E, r);
    else
        rows<W, D, false, true>(down, x, out[0].x, sizeof(Route) / 4, r - E);
}
__global__ void input_window(const half *em, const int *tok, float *streams) {
    int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float x = __half2float(em[size_t(tok[t]) * D + i]);
    streams += 3 * D * t;
    streams[i] = streams[i + D] = streams[i + 2 * D] = x;
}
__global__ void position(const int *pos, int *cursor) { cursor[threadIdx.x] = *pos + threadIdx.x; }
template <int W>
__global__ void convolution(const float *src, const float *filt, const float *prev, float *dst,
                            float *saved) {
    int i = blockIdx.x * 128 + threadIdx.x;
    float3 h = reinterpret_cast<const float3 *>(prev)[i];
    float4 w = reinterpret_cast<const float4 *>(filt)[i];
#pragma unroll
    for (int t = 0; t < W; t++) {
        float u = src[i + t * 18528];
        dst[t * CV + i] = silu(h.x * w.x + h.y * w.y + h.z * w.z + u * w.w);
        h = {h.y, h.z, u};
        reinterpret_cast<float3 *>(saved + t * STATE)[i] = h;
    }
}
template <int W>
__global__ void recurrence(const float *qkv, const float *proj, const float *params,
                           const float *prev, float *y, float *saved) {
    int lane = threadIdx.x % 32, v = blockIdx.x * 4 + threadIdx.x / 32, h = v / 64;
    float4 z = reinterpret_cast<const float4 *>(prev + v * 128)[lane];
#pragma unroll 1
    for (int t = 0; t < W; t++) {
        float x = proj[h] + params[h + 24];
        float d = expf(-params[h] * (x > 20.f ? x : log1pf(expf(x))));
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
        reinterpret_cast<float4 *>(saved + t * STATE + 3 * CV + v * 128)[lane] = z;
        float4 q = reinterpret_cast<const float4 *>(qkv + h * 128)[lane];
        float dot = sum(z.x * q.x + z.y * q.y + z.z * q.z + z.w * q.w);
        if (!lane)
            y[t * 1536 + v] = dot * 0.08838834765f;
        proj += 18528;
        qkv += CV;
    }
}
} // namespace verify75
namespace verify75 {
#include "dual.cuh"
#include "decide.cuh"
#include "multi.cuh"
} // namespace verify75
#include "expert.cuh"
namespace verify75 {
template <int W> static void dispatch(int short_ctx) {
    use(0);
    input_window<<<dim3(12, W), 256, 0, main_s[0]>>>(embedding, in, buf[0]->wide);
    int last = 0, id[2] = {};
    position<<<1, W, 0, main_s[0]>>>(&work[0]->pos, buf[0]->pos);
    for (const Entry &e : layers) {
        const Layer &a = e.layer;
        Dual z = remote[&e - layers.data()];
        int d = e.rank, r = d ^ 1;
        auto w = buf[d], other = buf[r];
        auto s = main_s[d], local = side_s[d], peer = side_s[r];
        if (last != d) {
            CK(cudaEventRecord(handoff[last], main_s[last]));
            use(d);
            CK(cudaStreamWaitEvent(s, handoff[last]));
            send_words<<<36 * W, 256, 0, s>>>(w->wide, other->wide, W * 3 * D);
            position<<<1, W, 0, s>>>(&work[d]->pos, w->pos);
            last = d;
        }
        auto run = [&](int dev, cudaStream_t st, Buffer *p) {
            route_work<W>(a.bank[dev], &e - layers.data(), dev, p, st);
        };
        if (a.router) {
            readwide<<<W, 512, 0, s>>>(w->wide, a.sr, a.sn, w->x);
            shortcut<W><<<(E + L) / 4, 128, 0, s>>>(a.router, a.down, w->x, w->gate, w->input);
            route<<<W, E, 0, s>>>(w->gate, a.bias, w->input, a.hist);
            CK(cudaEventRecord(fork_ev[d], s));
            CK(cudaStreamWaitEvent(local, fork_ev[d]));
            run(d, local, w);
            use(r);
            CK(cudaStreamWaitEvent(peer, fork_ev[d]));
            send_words<<<4 * W, 256, 0, peer>>>(other->input, w->input, W * sizeof(Route) / 4);
            run(r, peer, other);
            send_words<<<30 * W, 256, 0, peer>>>(w->other, other->partial, W * T * L);
            CK(cudaEventRecord(end_ev[r], peer));
            use(d);
            CK(cudaStreamWaitEvent(local, end_ev[r]));
            merge<<<W, L, 0, local>>>(w->partial, w->other, a.ln, w->latent);
            matw<W, L><<<D / 4, 128, 0, local>>>(a.up, w->latent, w->c, D);
            CK(cudaEventRecord(end_ev[d], local));
        }
        if (a.ar) {
            readwide<<<W, 512, 0, s>>>(w->wide, a.ar, a.an, w->x,
                                       (compact75::wires & 1) && z.qkv ? other->hidden : nullptr);
            if (a.filt) {
                float *saved = states[d] + (id[d]++) * capacity * STATE;
                linear<W, D, 18528>(d, a.qkv, z.qkv, w->x, w->mix, true);
                convolution<W><<<132, 128, 0, s>>>(w->mix, a.filt, a.cache, w->qkv, saved);
                l2<<<dim3(96, W), 128, 0, s>>>(w->qkv);
                recurrence<W>
                    <<<384, 128, 0, s>>>(w->qkv, w->mix + 18432, a.decay, a.rec, w->y, saved);
                gate_norm<<<dim3(24, W), 64, 0, s>>>(w->y, w->mix + 16896, a.on,
                                                     (compact75::wires & 1) && z.o ? other->hidden
                                                                                   : nullptr);
                linear<W, 1536, D>(d, a.o, z.o, w->y, w->a, true);
            } else {
                linear<W, D, 4608>(d, a.qkv, z.qkv, w->x, w->mix, true);
                apply_multi<W>(e.index, w, d, s, short_ctx, &e - layers.data());
                linear<W, 4096, D>(d, a.o, z.o, w->y, w->a, true);
            }
            writewide<<<dim3(12, W), 256, 0, s>>>(w->wide, a.ar, w->a, nullptr);
        }
        if (a.fr) {
            readwide<<<W, 512, 0, s>>>(w->wide, a.fr, a.fn, w->x,
                                       (compact75::wires & 1) && striped ? other->x : nullptr);
            if (a.router) {
                if (striped)
                    ff<W, 4096>(d, a, z, w, other);
                else {
                    linear<W, D, 4096, true>(d, a.w1, z.w1, w->x, w->hidden);
                    linear<W, 4096, D>(d, a.w2, z.w2, w->hidden, w->b);
                }
                CK(cudaStreamWaitEvent(s, end_ev[d]));
            } else {
                if (striped)
                    ff<W, 12288>(d, a, z, w, other);
                else {
                    linear<W, D, 12288, true>(d, a.w1, z.w1, w->x, w->hidden);
                    linear<W, 12288, D>(d, a.w2, z.w2, w->hidden, w->b);
                }
            }
            writewide<<<dim3(12, W), 256, 0, s>>>(w->wide, a.fr, w->b, a.router ? w->c : nullptr,
                                                  striped ? w->a : nullptr);
        }
    }
    readwide<<<W, 512, 0, main_s[1]>>>(buf[1]->wide, final_r, final_n, aux,
                                       (compact75::wires & 1) ? buf[0]->x : nullptr);
    CK(cudaEventRecord(fork_ev[1], main_s[1]));
    if (compact75::flags & 16)
        compact75::run<W, D>(V / 2, main_s[1], head1, aux, out + V / 2, V);
    else
        matw<W, D><<<V / 8, 128, 0, main_s[1]>>>(head1, aux, out + V / 2, V);
    use(0);
    CK(cudaStreamWaitEvent(side_s[0], fork_ev[1]));
    if (!(compact75::wires & 1))
        send_words<<<12 * W, 256, 0, side_s[0]>>>(buf[0]->x, aux, W * D);
    if (compact75::flags & 16)
        compact75::run<W, D>(V / 2, side_s[0], head0, buf[0]->x, buf[0]->head, V / 2);
    else
        matw<W, D><<<V / 8, 128, 0, side_s[0]>>>(head0, buf[0]->x, buf[0]->head, V / 2);
    for (int j = 0; j < W; j++)
        send_words<<<V / 512, 256, 0, side_s[0]>>>(out + j * V, buf[0]->head + j * (V / 2), V / 2);
    CK(cudaEventRecord(end_ev[0], side_s[0]));
    use(1);
    CK(cudaStreamWaitEvent(main_s[1], end_ev[0]));
    pick75::run(W, out, in, buf[1]->wide, main_s[1]);
    CK(cudaEventRecord(handoff[1], main_s[1]));
    use(0);
    CK(cudaStreamWaitEvent(main_s[0], handoff[1]));
    CK(cudaGetLastError());
}
struct StatePtrs {
    float *cache[32];
    float *rec[32];
};
static StatePtrs ptr[2];
static int count[2];
__global__ void commit(StatePtrs a, const float *src, int n, int *pos, int capacity) {
    int i = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
    if (!i && !j)
        *pos += n;
    if (i >= STATE / 4)
        return;
    const auto *p = reinterpret_cast<const float4 *>(src + ((j * capacity + n - 1) * STATE));
    if (i < 3 * CV / 4)
        reinterpret_cast<float4 *>(a.cache[j])[i] = p[i];
    else
        reinterpret_cast<float4 *>(a.rec[j])[i - 3 * CV / 4] = p[i];
}
extern "C" const char *setup_verify(int width, int *tokens, float *results, float *hidden) {
    try {
        if (width < 2 || width > WMAX || capacity)
            throw std::runtime_error("invalid window");
        in = tokens;
        out = results;
        aux = hidden;
        capacity = width;
        for (auto &e : layers) {
            if (e.layer.ar && !e.layer.filt && !e.index.table)
                throw std::runtime_error("DSA cache not registered");
            if (e.layer.filt) {
                int d = e.rank, j = count[d]++;
                ptr[d].cache[j] = e.layer.cache;
                ptr[d].rec[j] = e.layer.rec;
            }
        }
        for (int d = 0; d < 2; d++) {
            use(d);
            CK(cudaMalloc(buf + d, sizeof(Buffer)));
            CK(cudaMalloc(multi + d, sizeof(Multi)));
            bool need_fallback = false;
            for (int j = 0; j < int(layers.size()); j++)
                if (layers[j].layer.router && !policies[j][d].score)
                    need_fallback = true;
            if (need_fallback) {
                CK(cudaMalloc(plans + d, sizeof(Plan)));
                CK(cudaMalloc(staging + d, 2 * BYTES * width * T));
            }
            CK(cudaMalloc(states + d, sizeof(float) * STATE * width * count[d]));
        }
    }
    GUARD;
}
extern "C" const char *verify_at(int width, int pos) {
    const int short_ctx = pos >= 8192 ? 2 : (pos >= 0 && pos + width <= 2048);
    const int key = width + short_ctx * (WMAX + 1);
    try {
        if (width < 2 || width > capacity || pos > parallel_select::N - width)
            throw std::runtime_error("invalid window size or position");
        use(0);
        if (!windows[key]) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(main_s[0], cudaStreamCaptureModeThreadLocal));
            switch (width) {
            case 2:
                dispatch<2>(short_ctx);
                break;
            case 3:
                dispatch<3>(short_ctx);
                break;
            case 4:
                dispatch<4>(short_ctx);
                break;
            case 5:
                dispatch<5>(short_ctx);
                break;
            case 6:
                dispatch<6>(short_ctx);
                break;
            }
            CK(cudaStreamEndCapture(main_s[0], &graph));
            CK(cudaGraphInstantiate(windows + key, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(windows[key], main_s[0]));
        CK(cudaStreamSynchronize(main_s[0]));
    }
    GUARD;
}
extern "C" const char *verify(int width) { return verify_at(width, -1); }
extern "C" const char *commit_accepted(int n) {
    try {
        if (n < 1 || n > capacity)
            throw std::runtime_error("invalid prefix length");
        for (int d = 0; d < 2; d++) {
            use(d);
            commit<<<dim3((STATE + 1023) / 1024, count[d]), 256, 0, main_s[d]>>>(
                ptr[d], states[d], n, &work[d]->pos, capacity);
            CK(cudaGetLastError());
        }
        for (int d = 1; d >= 0; d--) {
            use(d);
            CK(cudaStreamSynchronize(main_s[d]));
        }
    }
    GUARD;
}
extern "C" const char *read_hidden(float *dst) {
    try {
        use(1);
        CK(cudaMemcpy(dst, work[1]->x, D * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cudaDeviceSynchronize());
    }
    GUARD;
}
} // namespace verify75

namespace verify75 {
static void clear_windows() {
    use(0);
    for (auto &exec : windows)
        if (exec) {
            CK(cudaGraphExecDestroy(exec));
            exec = nullptr;
        }
}
// Test the wide kernels independently. Graph capture freezes both choices.
extern "C" const char *verify_features(int mask) {
    try {
        if (mask < 0 || mask > 3)
            throw std::runtime_error("invalid verifier mask");
        if (compact75::wide_flags != unsigned(mask)) {
            clear_windows();
            compact75::wide_flags = unsigned(mask);
        }
    }
    GUARD;
}
extern "C" const char *set_transport(int mask) {
    try {
        if (mask < 0 || mask > 15)
            throw std::runtime_error("invalid transport mask");
        clear_windows();
        compact75::wires = mask;
    }
    GUARD;
}
extern "C" const char *expert_panels(int mode) {
    try {
        if (mode < 0 || mode > 4)
            throw std::runtime_error("invalid expert panel mode");
        clear_windows();
        panel_mode = mode;
    }
    GUARD;
}
extern "C" const char *schedule(int mode) {
    try {
        clear_windows();
        expert_mode = mode;
    }
    GUARD;
}
extern "C" const char *bind_picks(int *buffer) {
    try {
        clear_windows();
        use(1);
        pick75::cpu_ids = nullptr;
        if (buffer)
            CK(cudaHostGetDevicePointer((void **)&pick75::cpu_ids, buffer, 0));
        use(0);
    }
    GUARD;
}
extern "C" const char *release_verify() {
    try {
        clear_windows();
        for (int d = 0; d < 2; d++) {
            use(d);
            CK(cudaFree(multi[d]));
            multi[d] = nullptr;
            CK(cudaFree(buf[d]));
            buf[d] = nullptr;
            CK(cudaFree(states[d]));
            states[d] = nullptr;
            CK(cudaFree(plans[d]));
            plans[d] = nullptr;
            CK(cudaFree(staging[d]));
            staging[d] = nullptr;
            count[d] = 0;
        }
        for (auto &m : part)
            m = {};
        pick75::cpu_ids = nullptr;
        capacity = 0;
    }
    GUARD;
}
} // namespace verify75
