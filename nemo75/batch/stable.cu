// Bind one aggregate order for each dense projection. The regular cuBLAS
// heuristic can switch K reductions with the number of unprocessed tokens.
// The service serializes clients, each GPU has its own handle.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <map>
#include <tuple>

namespace fixed_order {
#define LT(call)                                                                                   \
    do {                                                                                           \
        cublasStatus_t status = (call);                                                            \
        if (status != CUBLAS_STATUS_SUCCESS)                                                       \
            return int(status);                                                                    \
    } while (0)
struct Matrices {
    cublasLtMatrixLayout_t w{}, x{}, y{};
    Matrices() = default;
    Matrices(const Matrices &) = delete;
    ~Matrices() {
        if (w)
            cublasLtMatrixLayoutDestroy(w);
        if (x)
            cublasLtMatrixLayoutDestroy(x);
        if (y)
            cublasLtMatrixLayoutDestroy(y);
    }
    int init(int k, int n, int rows, bool half) {
        LT(cublasLtMatrixLayoutCreate(&w, CUDA_R_16F, k, n, k));
        LT(cublasLtMatrixLayoutCreate(&x, CUDA_R_16F, k, rows, k));
        LT(cublasLtMatrixLayoutCreate(&y, half ? CUDA_R_16F : CUDA_R_32F, n, rows, n));
        return 0;
    }
};
struct Choice {
    cublasLtMatmulAlgo_t algo{};
    bool ready = false;
};
struct Device {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t op{};
    cublasLtMatmulPreference_t pref{};
    std::map<std::tuple<int, int, bool>, Choice> known;
    int init() {
        LT(cublasLtCreate(&handle));
        LT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans = CUBLAS_OP_T;
        LT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        LT(cublasLtMatmulPreferenceCreate(&pref));
        unsigned no_split = CUBLASLT_REDUCTION_SCHEME_NONE;
        LT(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                &no_split, sizeof(no_split)));
        return 0;
    }
    int plan(int k, int n, bool half, Choice &dst) {
        Matrices ref;
        int rc = ref.init(k, n, 4096, half);
        if (rc)
            return rc;
        cublasLtMatmulHeuristicResult_t list[12]{};
        int found = 0;
        LT(cublasLtMatmulAlgoGetHeuristic(handle, op, ref.w, ref.x, ref.y, ref.y, pref, 12, list,
                                          &found));
        for (int i = 0; i < found; i++) {
            int split = 0;
            size_t written = 0;
            if (list[i].state != CUBLAS_STATUS_SUCCESS || list[i].workspaceSize)
                continue;
            LT(cublasLtMatmulAlgoConfigGetAttribute(&list[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                    &split, sizeof(split), &written));
            if (split > 1)
                continue;
            dst.algo = list[i].algo;
            dst.ready = true;
            return 0;
        }
        return -10;
    }
    int run(int k, int n, int rows, bool half, const void *x, const void *w, void *out,
            cudaStream_t stream) {
        if (!handle) {
            int rc = init();
            if (rc)
                return rc;
        }
        Choice &dst = known[std::make_tuple(k, n, half)];
        if (!dst.ready) {
            int rc = plan(k, n, half, dst);
            if (rc)
                return rc;
        }
        Matrices desc;
        int rc = desc.init(k, n, rows, half);
        if (rc)
            return rc;
        cublasLtMatmulHeuristicResult_t result{};
        LT(cublasLtMatmulAlgoCheck(handle, op, desc.w, desc.x, desc.y, desc.y, &dst.algo, &result));
        if (result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize)
            return -11;
        const float alpha = 1, beta = 0;
        LT(cublasLtMatmul(handle, op, &alpha, w, desc.w, x, desc.x, &beta, out, desc.y, out, desc.y,
                          &dst.algo, nullptr, 0, stream));
        return 0;
    }
};
static Device devices[2];
extern "C" int stable_mm(int k, int n, int rows, int half, const void *x, const void *w, void *out,
                         cudaStream_t stream) {
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d > 1)
        return -1;
    return devices[d].run(k, n, rows, half, x, w, out, stream);
}
#undef LT
} // namespace fixed_order
