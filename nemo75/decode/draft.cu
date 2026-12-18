// The MTP layer only produces proposals. Verification always runs all layers
// and the full 262144-way head with the target arithmetic.
#define DRAFT_ONLY
#include "../sm75.cu"
#include "packing.cuh"
namespace mtp {
struct Args {
    const half *embedding, *head0, *head1;
    const float *norm_e, *norm_h;
    const half *mix;
    const float *attn_norm, *ffn_norm, *shortcut;
    const half *qkv, *o, *w1, *w2, *router, *down, *up;
    const float *bias, *ln, *final_norm;
    Bank banks[2];
    IndexLayer index;
    int *tokens;
    const float *hidden, *logits;
    float *result;
};
struct Command {
    int pos, token, row;
};
struct Workspace {
    Command cmd;
    int pos, stats[E], ids[V / 2];
    float joined[2 * D], h[D], x[D], scratch[D], scores[V / 2], best[512];
    int winners[512];
    Work w;
};
static Args a;
static Workspace *p[2];
static cudaStream_t main, side, peer;
static cudaEvent_t fork_a, fork_b, done_a, done_b;
static cudaGraphExec_t graphs[6], refresh[6], extra[6];
static int mode;
static int common = 0;
__global__ void fixed_ids(int *ids) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    ids[i] = i;
}
__global__ void start(const Command *c, int *pos, int *tok, float *h, const float *previous) {
    int i = blockIdx.x * 256 + threadIdx.x;
    h[i] = previous[c->row * D + i];
    if (!i) {
        *pos = c->pos;
        tok[0] = c->token;
    }
}
__global__ void norm(const float *x, const float *scale, float *out, const float *y = nullptr,
                     const float *z = nullptr, const float *r = nullptr) {
    float vals[6], s = 0.f;
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int i = j * 512 + threadIdx.x;
        float v = x[i] + (y ? y[i] : 0.f) + (z ? z[i] : 0.f) + (r ? r[i] : 0.f);
        vals[j] = v;
        s += v * v;
    }
    float inv = rsqrtf(reduce(s) / D + 1e-5f);
#pragma unroll
    for (int j = 0; j < 6; j++) {
        int i = j * 512 + threadIdx.x;
        out[i] = vals[j] * inv * scale[i];
    }
}
__global__ void copy(float *dst, const float *src) {
    int i = blockIdx.x * 256 + threadIdx.x;
    dst[i] = src[i];
}
// Per 32-stripe winner of previous target logits. Interleave vocabulary
// indices so neighboring frequent tokens do not compete for a single slot.
__global__ void pick(const float *logits, const Command *c, int *ids, int offset, int width,
                     int fixed) {
    int i = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    int j = offset + i + width * l;
    float v = l < ((V / 2) / width) && j >= fixed ? logits[c->row * V + j] : -INFINITY;
    best(v, j);
    if (!l)
        ids[i] = j - offset;
}
static bool packed_head;
extern "C" int draft_packed(int value) {
    packed_head = bool(value);
    return 0;
}
template <bool packed>
__global__ void head(const half *w, const float *x, const int *ids, float *scores) {
    int r = blockIdx.x * 4 + threadIdx.x / 32, l = threadIdx.x % 32;
    int row = ids ? ids[r] : r;
    float s = 0.f;
#pragma unroll 2
    for (int j = l * 8; j < D; j += 256) {
        uint4 w4;
        compact75::Block codes;
        if constexpr (packed)
            codes.load(reinterpret_cast<const unsigned *>(w), (row * D + j) / 8);
        else
            w4 = *reinterpret_cast<const uint4 *>(w + row * D + j);
        float4 v[2] = {*reinterpret_cast<const float4 *>(x + j),
                       *reinterpret_cast<const float4 *>(x + j + 4)};
#pragma unroll
        for (int i = 0; i < 8; i++) {
            half elem = packed ? __ushort_as_half(codes.at(i)) : reinterpret_cast<half *>(&w4)[i];
            s = fmaf(__half2float(elem), reinterpret_cast<float *>(v)[i], s);
        }
    }
    s = sum(s);
    if (!l)
        scores[r] = s;
}
template <bool last>
__global__ void maximum(const float *scores, const int *ids, int offset, float *values,
                        int *indices, int n) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int idx = last && i >= n ? V : (ids ? ids[i] : i) + offset;
    float v = last && i >= n ? -INFINITY : scores[i];
    if (last)
        n = (n + 31) / 32;
    best(v, idx);
    __shared__ float vals[16];
    __shared__ int tags[16];
    if (!(threadIdx.x & 31)) {
        vals[threadIdx.x / 32] = v;
        tags[threadIdx.x / 32] = idx;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < n ? vals[threadIdx.x] : -INFINITY;
        idx = threadIdx.x < n ? tags[threadIdx.x] : V;
        best(v, idx);
        if (!threadIdx.x) {
            values[blockIdx.x] = v;
            indices[blockIdx.x] = idx;
        }
    }
}
// Conservative proxy for uncertainty. The runner-up within the winning
// block is not tracked, so this is not an exact probability or a target logit.
__global__ void margin(const float *bests, const int *ids, int count, float *top,
                       const int *winner) {
    float other = -INFINITY;
    for (int j = threadIdx.x; j < count; j += 32)
        if (ids[j] != *winner)
            other = fmaxf(other, bests[j]);
    for (int s = 16; s; s /= 2)
        other = fmaxf(other, __shfl_xor_sync(~0u, other, s));
    if (!threadIdx.x)
        *top -= other;
}
#include "tp_draft.cuh"
static void projection(int d) {
    auto s = d ? peer : main;
    auto u = p[d];
    auto w = d ? a.head1 : a.head0;
    int n = mode ? mode * 4096 + (d ? 0 : common) : V / 2;
    if (d)
        copy<<<12, 256, 0, s>>>(u->h, p[0]->h);
    if (packed_head)
        head<true><<<n / 4, 128, 0, s>>>(w, u->h, mode ? u->ids : nullptr, u->scores);
    else if (mode)
        head<false><<<n / 4, 128, 0, s>>>(w, u->h, u->ids, u->scores);
    else
        mat<D><<<n / 4, 128, 0, s>>>(w, u->h, u->scores);
    int base = d ? (mode ? (mode * 4096 + common) / 512 : n / 512) : 0;
    maximum<false><<<n / 512, 512, 0, s>>>(u->scores, mode ? u->ids : nullptr, d * V / 2,
                                           p[0]->best + base, p[0]->winners + base, 16);
}

// The verifier can accept the *last* proposal. Its KV has never been
// materialized. Recreate every additional accepted row from target h, never
// from speculative h. This also repairs the other accepted draft rows.
__global__ void store(half **table, const Command *c, int j, const float *mix, const float *keys) {
    int i = threadIdx.x;
    int pos = c->pos - c->row + j;
    table[0][pos * 512 + i] = __float2half(mix[i]);
    if (i < 128)
        table[1][pos * 128 + i] = __float2half(keys[i]);
}
static void repair(int count) {
    auto u = p[0];
    auto w = &u->w;
    for (int j = 0; j < count; j++) {
        embed<<<12, 256, 0, main>>>(a.embedding, a.tokens + j + 1, w->wide);
        norm<<<1, 512, 0, main>>>(w->wide, a.norm_e, u->joined);
        copy<<<12, 256, 0, main>>>(u->h, a.hidden + j * D);
        norm<<<1, 512, 0, main>>>(u->h, a.norm_h, u->joined + D);
        both<0, 2 * D, D>(a.mix, u->joined, u->x);
        norm<<<1, 512, 0, main>>>(u->x, a.attn_norm, w->x);
        mat<D><<<128, 128, 0, main>>>(a.qkv + 4096 * D, w->x, w->mix);
        auto tmp = nano_decode::temp[0];
        mat<D><<<33, 128, 0, main>>>(a.index.kw, w->x, tmp->kw);
        nano_decode::ln<128><<<1, 128, 0, main>>>(tmp->kw, a.index.kwt, a.index.kb, tmp->keys);
        store<<<1, 512, 0, main>>>(a.index.table, &u->cmd, j, w->mix, tmp->keys);
    }
}
// Lookup table for the draft, never read by the target.
struct Hints {
    unsigned char prior[V], history[V];
};
static Hints *hints;
// The two bonuses affect the shortlist only. Scores and acceptance are
// computed with unmodified MTP weights and all target vocabulary entries.
extern "C" const char *draft_prior(const unsigned char *cpu) {
    try {
        CK(cudaSetDevice(0));
        if (!hints)
            CK(cudaMalloc(&hints, sizeof(Hints)));
        CK(cudaMemcpy(hints->prior, cpu, V, cudaMemcpyHostToDevice));
        CK(cudaMemset(hints->history, 0, V));
    }
    GUARD;
}
extern "C" const char *begin_history() {
    try {
        CK(cudaSetDevice(0));
        if (hints)
            CK(cudaMemsetAsync(hints->history, 0, V, main));
    }
    GUARD;
}
__global__ void record_history(Hints *hints, const Command *c, const int *tok) {
    // row is the number of accepted proposals from the previous window.
    // The latest target token is guaranteed, even on a complete mismatch.
    hints->history[c->token] = 1;
    for (int j = 1; j <= c->row; j++)
        hints->history[tok[j]] = 1;
}
template <int width>
__global__ void shortlist(const float *logits, const Command *cmd, int *ids, int offset, int fixed,
                          Hints *lookup, float a, float b) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int index = offset + i;
    float high = -INFINITY;
    const float *row = logits + cmd->row * V;
#pragma unroll
    for (int k = 0; k < V / 2 / width; k++) {
        int id = offset + i + k * width;
        float value = row[id];
        value += lookup->prior[id] * a + lookup->history[id] * b;
        if (id >= fixed && value > high) {
            high = value;
            index = id;
        }
    }
    ids[i] = index - offset;
}
template <int width> static void shortlist_pair(Workspace *u) {
    record_history<<<1, 1, 0, main>>>(hints, &u->cmd, a.tokens);
    shortlist<width><<<width / 128, 128, 0, main>>>(a.logits, &u->cmd, u->ids + common, 0, common,
                                                    hints, 4.f, 6.f);
    shortlist<width>
        <<<width / 128, 128, 0, main>>>(a.logits, &u->cmd, p[1]->ids, V / 2, 0, hints, 4.f, 6.f);
}

static void dispatch(int steps, int first = 0) {
    auto u = p[0];
    auto w = &u->w, other = &p[1]->w;
    if (!first)
        start<<<12, 256, 0, main>>>(&u->cmd, &u->pos, a.tokens, u->h, a.hidden);
    if (!first && mode) {
        if (common)
            fixed_ids<<<common / 256, 256, 0, main>>>(u->ids);
        if (common && mode == 1)
            shortlist_pair<4096>(u);
        else if (common && mode == 2)
            shortlist_pair<8192>(u);
        else {
            pick<<<1024 * mode, 128, 0, main>>>(a.logits, &u->cmd, u->ids + common, 0, 4096 * mode,
                                                common);
            pick<<<1024 * mode, 128, 0, main>>>(a.logits, &u->cmd, p[1]->ids, V / 2, 4096 * mode,
                                                0);
        }
    }
    for (int j = first; j < steps; j++) {
        embed<<<12, 256, 0, main>>>(a.embedding, a.tokens + j, w->wide);
        norm<<<1, 512, 0, main>>>(w->wide, a.norm_e, u->joined);
        norm<<<1, 512, 0, main>>>(u->h, a.norm_h, u->joined + D);
        both<0, 2 * D, D>(a.mix, u->joined, u->x);
        norm<<<1, 512, 0, main>>>(u->x, a.shortcut, w->x);
        mat<D><<<E / 4, 128, 0, main>>>(a.router, w->x, w->logits);
        route<<<1, E, 0, main>>>(w->logits, a.bias, &w->input, u->stats);
        mat<D, false, true><<<L / 4, 128, 0, main>>>(a.down, w->x, w->input.x);
        CK(cudaEventRecord(fork_a, main));
        CK(cudaStreamWaitEvent(side, fork_a));
        expert<false><<<dim3(H / 4, T), 128, 0, side>>>(a.banks[0], &w->input, nullptr, w->tmp);
        expert<true><<<dim3(L / 4, T), 128, 0, side>>>(a.banks[0], &w->input, w->tmp, w->partial);
        CK(cudaEventRecord(done_a, side));
        CK(cudaSetDevice(1));
        CK(cudaStreamWaitEvent(peer, fork_a));
        copy<<<1, sizeof(Route) / 4, 0, peer>>>(other->input.x, w->input.x);
        expert<false>
            <<<dim3(H / 4, T), 128, 0, peer>>>(a.banks[1], &other->input, nullptr, other->tmp);
        expert<true><<<dim3(L / 4, T), 128, 0, peer>>>(a.banks[1], &other->input, other->tmp,
                                                       other->partial);
        copy<<<30, 256, 0, peer>>>(w->other, other->partial);
        CK(cudaEventRecord(done_b, peer));
        CK(cudaSetDevice(0));
        norm<<<1, 512, 0, main>>>(u->x, a.attn_norm, w->x);
        both<1, D, 4608>(a.qkv, w->x, w->mix);
        nano_decode::apply(a.index, w->x, w->mix, &u->pos, w->y, 0, main, true);
        both<2, 4096, D>(a.o, w->y, w->a);
        norm<<<1, 512, 0, main>>>(u->x, a.ffn_norm, w->x, w->a);
        both<3, D, 4096, true>(a.w1, w->x, w->hidden);
        both<4, 4096, D>(a.w2, w->hidden, w->b);
        CK(cudaStreamWaitEvent(main, done_a));
        CK(cudaStreamWaitEvent(main, done_b));
        merge<<<1, L, 0, main>>>(w->partial, w->other, a.ln, w->x);
        mat<L><<<D / 4, 128, 0, main>>>(a.up, w->x, w->c);

        norm<<<1, 512, 0, main>>>(u->x, a.final_norm, u->h, w->a, w->b, w->c);

        CK(cudaEventRecord(fork_b, main));
        CK(cudaSetDevice(1));
        CK(cudaStreamWaitEvent(peer, fork_b));
        projection(1);
        CK(cudaEventRecord(done_b, peer));
        CK(cudaSetDevice(0));
        projection(0);
        CK(cudaStreamWaitEvent(main, done_b));
        int size = mode ? mode * 16 + common / 512 : 512;
        maximum<true><<<1, (size + 31) / 32 * 32, 0, main>>>(u->best, u->winners, 0, a.result + j,
                                                             a.tokens + j + 1, size);
        margin<<<1, 32, 0, main>>>(u->best, u->winners, size, a.result + j, a.tokens + j + 1);
        addpos<<<1, 1, 0, main>>>(&u->pos);
    }
    CK(cudaGetLastError());
}
extern "C" const char *draft_init(const Args *args, size_t bytes, int reduce_vocab) {
    try {
        if (bytes != sizeof(Args))
            throw std::runtime_error("invalid MTP ABI");
        a = *args;
        if (reduce_vocab < 0 || reduce_vocab > 32 || (reduce_vocab & (reduce_vocab - 1)))
            throw std::runtime_error("invalid vocabulary mode");
        mode = reduce_vocab;
        common = hints && (mode == 1 || mode == 2) ? 8192 : 0;
        if (mode && (mode * 4096 + common > V / 2))
            throw std::runtime_error("MTP subset exceeds per-GPU projection");
        CK(cudaSetDevice(0));
        for (auto &g : graphs)
            if (g) {
                CK(cudaGraphExecDestroy(g));
                g = nullptr;
            }
        for (auto &g : extra)
            if (g) {
                CK(cudaGraphExecDestroy(g));
                g = nullptr;
            }
        for (auto &g : refresh)
            if (g) {
                CK(cudaGraphExecDestroy(g));
                g = nullptr;
            }
        if (!main) {
            CK(cudaMalloc(p, sizeof(Workspace)));
            CK(cudaMemset(p[0], 0, sizeof(Workspace)));
            CK(cudaMalloc(nano_decode::temp, sizeof(nano_decode::Temp)));
            CK(cudaStreamCreateWithFlags(&main, cudaStreamNonBlocking));
            CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&fork_a, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&fork_b, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&done_a, cudaEventDisableTiming));
            CK(cudaSetDevice(1));
            CK(cudaMalloc(p + 1, sizeof(Workspace)));
            CK(cudaStreamCreateWithFlags(&peer, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&done_b, cudaEventDisableTiming));
            CK(cudaSetDevice(0));
        }
    }
    GUARD;
}
extern "C" const char *extend_draft(int row) {
    try {
        CK(cudaSetDevice(0));
        if (row < 1 || row > 4)
            throw std::runtime_error("invalid extension");
        if (!extra[row]) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(main, cudaStreamCaptureModeThreadLocal));
            dispatch(row + 1, row);
            CK(cudaStreamEndCapture(main, &graph));
            CK(cudaGraphInstantiate(extra + row, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(extra[row], main));
        CK(cudaStreamSynchronize(main));
    }
    GUARD;
}
extern "C" const char *propose(int pos, int token, int row, int steps) {
    try {
        CK(cudaSetDevice(0));
        if (steps < 1 || steps > 5)
            throw std::runtime_error("invalid steps");
        Command c = {pos, token, row};
        CK(cudaMemcpy(&p[0]->cmd, &c, sizeof(c), cudaMemcpyHostToDevice));
        if (row < 0 || row > 5 || pos < row || token < 0 || token >= V)
            throw std::runtime_error("invalid prefix");
        if (row && !refresh[row]) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(main, cudaStreamCaptureModeThreadLocal));
            repair(row);
            CK(cudaStreamEndCapture(main, &graph));
            CK(cudaGraphInstantiate(refresh + row, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        if (row)
            CK(cudaGraphLaunch(refresh[row], main));
        if (!graphs[steps]) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(main, cudaStreamCaptureModeThreadLocal));
            dispatch(steps);
            CK(cudaStreamEndCapture(main, &graph));
            CK(cudaGraphInstantiate(graphs + steps, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(graphs[steps], main));
        CK(cudaStreamSynchronize(main));
    }
    GUARD;
}
} // namespace mtp
