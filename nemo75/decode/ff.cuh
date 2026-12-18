#pragma once
static bool striped = false;
extern "C" const char *set_striped(int value) {
    striped = value;
    return nullptr;
}
// Original GEMV processes 8 consecutive features per lane and reduces with
// XOR offsets 16,8,4,2,1. Ownership by lane parity preserves the order of
// the products and defers exactly the final XOR-1 addition until the join.
template <int W, int K> __global__ void project16(const half *w, const float *x, float *y) {
    verify75::rows<W, K, false, false, 16>(w, x, y, D, blockIdx.x * 8 + threadIdx.x / 16);
}
template <int W, int N, class B> static void ff(int d, const Layer &a, Dual z, B *w, B *peer) {
    int r = d ^ 1;
    auto s = main_s[d], p = main_s[r];
    CK(cudaEventRecord(handoff[d], s));
    if (compact75::flags & 4)
        compact75::run<W, D, true>(N / 2, s, a.w1, w->x, w->hidden, N / 2);
    else
        verify75::matw<W, D, true><<<N / 8, 128, 0, s>>>(a.w1, w->x, w->hidden, N / 2);
    if (compact75::flags & 8)
        compact75::run<W, N / 2, false, 16>(D, s, a.w2, w->hidden, w->b, D);
    else
        project16<W, N / 2><<<D / 8, 128, 0, s>>>(a.w2, w->hidden, w->b);
    use(r);
    CK(cudaStreamWaitEvent(p, handoff[d]));
    if (W == 1 || !(compact75::wires & 1))
        send_words<<<W * D / 256, 256, 0, p>>>(peer->x, w->x, W * D);
    if (compact75::flags & 4)
        compact75::run<W, D, true>(N / 2, p, z.w1, peer->x, peer->hidden, N / 2);
    else
        verify75::matw<W, D, true><<<N / 8, 128, 0, p>>>(z.w1, peer->x, peer->hidden, N / 2);
    bool direct = W > 1 && (compact75::wires & 4) && (compact75::flags & 8);
    if (compact75::flags & 8)
        compact75::run<W, N / 2, false, 16>(D, p, z.w2, peer->hidden, direct ? w->a : peer->b, D);
    else
        project16<W, N / 2><<<D / 8, 128, 0, p>>>(z.w2, peer->hidden, peer->b);
    if (!direct)
        send_words<<<W * D / 256, 256, 0, p>>>(w->a, peer->b, W * D);
    CK(cudaEventRecord(handoff[r], p));
    use(d);
    CK(cudaStreamWaitEvent(s, handoff[r]));
}
