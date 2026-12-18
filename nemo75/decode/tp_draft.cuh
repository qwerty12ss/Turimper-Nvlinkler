// Split only output rows, so local dot products and the reduction order
// stay identical. Call draft_init after binding to invalidate old graphs.
static const half *shards[5];
static cudaStream_t parallel;
static cudaEvent_t ready, returned;
extern "C" const char *draft_parallel(const half **weights) {
    try {
        memcpy(shards, weights, sizeof(shards));
        if (!parallel) {
            CK(cudaSetDevice(1));
            CK(cudaStreamCreateWithFlags(&parallel, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&returned, cudaEventDisableTiming));
            CK(cudaSetDevice(0));
            CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        }
    }
    GUARD;
}
template <int I, int K, int N, bool activate = false>
static void both(const half *w, const float *x, float *y) {
    if (!shards[I]) {
        mat<K, activate><<<N / 4, 128, 0, main>>>(w, x, y);
        return;
    }
    CK(cudaEventRecord(ready, main));
    mat<K, activate><<<N / 8, 128, 0, main>>>(w, x, y);
    CK(cudaSetDevice(1));
    CK(cudaStreamWaitEvent(parallel, ready));
    auto u = p[1];
    copy<<<K / 256, 256, 0, parallel>>>(u->joined, x);
    mat<K, activate><<<N / 8, 128, 0, parallel>>>(shards[I], u->joined, u->x);
    copy<<<N / 512, 256, 0, parallel>>>(y + N / 2, u->x);
    CK(cudaEventRecord(returned, parallel));
    CK(cudaSetDevice(0));
    CK(cudaStreamWaitEvent(main, returned));
}
