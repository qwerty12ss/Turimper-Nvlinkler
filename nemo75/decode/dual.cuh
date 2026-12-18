template <int W, int K, int N, bool activate = false>
static void linear(int d, const half *w, const half *peer, const float *x, float *y,
                   bool published = false) {
    int r = 1 - d;
    auto s = main_s[d], p = main_s[r];
    if (!peer) {
        matw<W, K, activate><<<N / 4, 128, 0, s>>>(w, x, y, N);
        return;
    }
    CK(cudaEventRecord(handoff[d], s));
    if (compact75::flags & (K == D ? 1 : 2))
        compact75::run<W, K, activate>(N / 2, s, w, x, y, N);
    else
        matw<W, K, activate><<<N / 8, 128, 0, s>>>(w, x, y, N);
    use(r);
    CK(cudaStreamWaitEvent(p, handoff[d]));
    if (!published || !(compact75::wires & 1))
        send_words<<<W * K / 256, 256, 0, p>>>(buf[r]->hidden, x, W * K);
    bool direct = (compact75::wires & (K == D ? 8 : 2)) && (compact75::flags & (K == D ? 1 : 2));
    if (compact75::flags & (K == D ? 1 : 2))
        compact75::run<W, K, activate>(N / 2, p, peer, buf[r]->hidden,
                                       direct ? y + N / 2 : buf[r]->mix, direct ? N : N / 2);
    else
        matw<W, K, activate><<<N / 8, 128, 0, p>>>(peer, buf[r]->hidden, buf[r]->mix, N / 2);
    if (!direct)
        join_rows<<<dim3((N / 2 + 255) / 256, W), 256, 0, p>>>(y, buf[r]->mix, N / 2);
    CK(cudaEventRecord(handoff[r], p));
    use(d);
    CK(cudaStreamWaitEvent(s, handoff[r]));
}
