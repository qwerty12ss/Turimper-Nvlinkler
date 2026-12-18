// Treat the verification rows as queries against the same append-only KV.
// Attention and the DSA classifier both observe a per-row causal boundary.
struct Multi {
    float x[WMAX * D], q[WMAX * 512], kw[WMAX * 132], keys[WMAX * 128];
    half query[WMAX * 4096], context[WMAX * 4096];
    float scores[WMAX * parallel_select::N], partial[WMAX * 128 * 4096], lse[WMAX * 128 * 16];
    int ids[WMAX * 2048], remap[WMAX * 2048], limit;
    parallel_select::Scratch scratch[WMAX];
};
static Multi *multi[2];
__global__ void store_multi(Multi *u, half **table, const float *z, const int *pos) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    int j = blockIdx.y, t = *pos + j;
    u->query[j * 4096 + i] = __float2half(z[j * 4608 + i]);
    if (i < 512)
        table[0][t * 512 + i] = __float2half(z[j * 4608 + 4096 + i]);
    if (i < 128)
        table[1][t * 128 + i] = __float2half(u->keys[j * 128 + i]);
}
__global__ void score_multi(Multi *u, half **table, const int *pos) {
    int j = blockIdx.y;
    nano_decode::score_row(u->q + j * 512, u->kw + j * 132, u->scores + j * parallel_select::N,
                           table, *pos + 1 + j);
}
// Duplicate a fixed part of the frozen index on the peer during verification.
// KV for attention itself stays on its owner; wide windows first filter their remote prefix.
struct Mirror {
    half **mirror;
    int cut;
};
static Mirror part[72];
// The address and partition are graph arguments. Only retire graphs that
// may refer to a previous partition, after all their launches have completed.
extern "C" const char *bind_mirrors(half ***tables, int cut) {
    try {
        if (cut < 0 || cut > 229376 || cut % 256 || layers.size() > 72)
            throw std::runtime_error("invalid DSA split");
        use(0);
        for (int w = 2; w <= capacity; w++) {
            auto &g = windows[2 * (WMAX + 1) + w];
            if (g) {
                CK(cudaGraphExecDestroy(g));
                g = nullptr;
            }
        }
        for (int i = 0; i < int(layers.size()); i++)
            part[i] = {tables[i], tables[i] ? cut : 0};
    }
    GUARD;
}
template <int W> __global__ void fetch_query(Multi *out, const Multi *in) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    out->q[i] = in->q[i];
    if (i < W * 4)
        out->kw[(i / 4) * 132 + 128 + i % 4] = in->kw[(i / 4) * 132 + 128 + i % 4];
}
// Only the first 2048 candidates of a prefix can be in a global top 2048.
// Keep them in original position order and recover their original IDs after
// the second selection. Padding masks out extra causal rows on the peer.
template <int W> __global__ void limits(Multi *p, int cut, const int *pos) {
    int i = threadIdx.x;
    if (!i)
        p->limit = pos ? *pos - cut + 2048 : cut - 1;
    if (!pos && i < W * W)
        p->scores[(i / W) * parallel_select::N + cut + i % W] = -INFINITY;
}
__global__ void gather_top(Multi *dst, const Multi *src, int cut) {
    int i = blockIdx.x * 256 + threadIdx.x, row = i / 2048, t = src->ids[i];
    dst->remap[i] = t;
    dst->scores[row * parallel_select::N + cut - 2048 + i % 2048] =
        src->scores[row * parallel_select::N + t];
}
__global__ void recover(Multi *u, int cut) {
    int i = blockIdx.x * 256 + threadIdx.x, j = u->ids[i];
    u->ids[i] = j < 2048 ? u->remap[(i / 2048) * 2048 + j] : j + cut - 2048;
}
static bool merge_prefix(int w, int cut) { return cut >= 163840 && w >= 3; }
template <int W> __global__ void share_scores(float *dst, const float *src) {
    int t = blockIdx.y * parallel_select::N + blockIdx.x * 256 + threadIdx.x;
    dst[t] = src[t];
}
template <int W>
static void distributed(Multi *u, half **local, const int *pos, int d, int layer,
                        bool merge = false) {
    auto s = main_s[d], peer = main_s[1 - d];
    auto p = multi[1 - d];
    auto mirror = part[layer];
    if (!mirror.cut) {
        many_query::score<W>
            <<<256, 128, 0, s>>>(u->q, u->kw, local, pos, u->scores, parallel_select::N);
        return;
    }
    // Keep the grid aligned to 68 SMs on TU102. Wider query tiles use
    // more registers and sustain fewer concurrent blocks. Keep the old
    // launch for smaller partitions with different utilization.
    constexpr int full_grid = W <= 3 ? 272 : (W == 4 ? 204 : 136);
    int grid = mirror.cut >= 196608 ? full_grid : 256;
    CK(cudaEventRecord(handoff[d], s));
    many_query::score<W, 16, 1>
        <<<grid, 128, 0, s>>>(u->q, u->kw, local, pos, u->scores, parallel_select::N, mirror.cut);
    if (merge)
        limits<W><<<1, 64, 0, s>>>(u, mirror.cut, pos);
    use(1 - d);
    CK(cudaStreamWaitEvent(peer, handoff[d]));
    fetch_query<W><<<2 * W, 256, 0, peer>>>(p, u);
    many_query::score<W, 16, 2><<<grid, 128, 0, peer>>>(p->q, p->kw, mirror.mirror, nullptr,
                                                        p->scores, parallel_select::N, mirror.cut);
    if (merge) {
        limits<W><<<1, 64, 0, peer>>>(p, mirror.cut, nullptr);
        parallel_select::run(W, parallel_select::N, p->scores, &p->limit, p->ids, p->scratch, peer);
        gather_top<<<8 * W, 256, 0, peer>>>(u, p, mirror.cut);
    } else
        share_scores<W><<<dim3(mirror.cut / 256, W), 256, 0, peer>>>(u->scores, p->scores);
    CK(cudaEventRecord(handoff[1 - d], peer));
    use(d);
    CK(cudaStreamWaitEvent(s, handoff[1 - d]));
}
template <int W>
static void apply_multi(const IndexLayer &a, Buffer *p, int d, cudaStream_t s, int mode,
                        int layer) {
    auto u = multi[d];
    if (mode != 1) {
        nano_decode::ln<D><<<W, 128, 0, s>>>(p->x, a.qw, a.qb, u->x);
        matw<W, D><<<128, 128, 0, s>>>(a.q, u->x, u->q, 512);
    }
    matw<W, D><<<33, 128, 0, s>>>(a.kw, p->x, u->kw, 132);
    nano_decode::ln<128, 132><<<W, 128, 0, s>>>(u->kw, a.kwt, a.kb, u->keys);
    store_multi<<<dim3(16, W), 256, 0, s>>>(u, a.table, p->mix, p->pos);
    if (mode != 1) {
        bool split = mode == 2 && (W <= 3 || (compact75::wide_flags & 1));
        bool merge = split && merge_prefix(W, part[layer].cut);
        if (split)
            distributed<W>(u, a.table, p->pos, d, layer, merge);
        else
            score_multi<<<dim3(512, W), 128, 0, s>>>(u, a.table, p->pos);
        if (merge) {
            int cut = part[layer].cut;
            parallel_select::run(W, parallel_select::N, u->scores + cut - 2048, &u->limit, u->ids,
                                 u->scratch, s);
            recover<<<8 * W, 256, 0, s>>>(u, cut);
        } else if (mode == 2)
            parallel_select::run(W, parallel_select::N, u->scores, p->pos, u->ids, u->scratch, s);
        else
            nano_index::select<512>
                <<<W, 512, 0, s>>>(u->scores, parallel_select::N, 0, p->pos, u->ids);
    }
    nano_attention::Args args = {u->query,   nullptr,    u->ids, 0,      4096,
                                 u->context, u->partial, u->lse, p->pos, a.table};
    nano_attention::attend<<<dim3(W, 128), 128, 0, s>>>(args);
    nano_attention::reduce_splits<<<dim3(16, W), 256, 0, s>>>(args, 128);
    nano_decode::unpack<<<16 * W, 256, 0, s>>>(
        u->context, p->y, (compact75::wires & 1) ? buf[1 - d]->hidden : nullptr);
}
