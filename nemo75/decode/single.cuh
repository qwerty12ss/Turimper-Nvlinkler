// Each GPU reads its own row shard. The idle peer computes the upper half
// while its expert stream continues. Only activations cross NVLink.
struct Dual {
    const half *qkv, *o, *w1, *w2;
};
static Dual remote[72];
extern "C" const char *set_peer(int i, const Dual *weights) {
    try {
        if (i < 0 || i >= int(layers.size()))
            throw std::runtime_error("invalid peer layer");
        remote[i] = *weights;
    }
    GUARD;
}
__global__ void join_rows(float *dst, const float *src, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        int row = blockIdx.y;
        dst[row * 2 * n + n + i] = src[row * n + i];
    }
}
template <int K, int N, bool activate = false>
static void single(int d, const half *w, const half *peer, const float *x, float *y) {
    int r = 1 - d;
    auto s = main_s[d], p = main_s[r];
    if (!peer) {
        mat<K, activate><<<N / 4, 128, 0, s>>>(w, x, y);
        return;
    }
    CK(cudaEventRecord(handoff[d], s));
    if (compact75::flags & (K == D ? 1 : 2))
        compact75::run<1, K, activate>(N / 2, s, w, x, y, N);
    else
        mat<K, activate><<<N / 8, 128, 0, s>>>(w, x, y);
    use(r);
    CK(cudaStreamWaitEvent(p, handoff[d]));
    send_words<<<K / 256, 256, 0, p>>>(work[r]->hidden, x, K);
    if (compact75::flags & (K == D ? 1 : 2))
        compact75::run<1, K, activate>(N / 2, p, peer, work[r]->hidden, work[r]->mix, N / 2);
    else
        mat<K, activate><<<N / 8, 128, 0, p>>>(peer, work[r]->hidden, work[r]->mix);
    send_words<<<(N / 2 + 255) / 256, 256, 0, p>>>(y + N / 2, work[r]->mix, N / 2);
    CK(cudaEventRecord(handoff[r], p));
    use(d);
    CK(cudaStreamWaitEvent(s, handoff[r]));
}
