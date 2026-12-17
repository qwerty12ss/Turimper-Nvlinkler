// H13 diagnostics only. Compares every bit including padding, NaNs, signed zeros.
// The expected rows come directly from the immutable, pinned Humming banks.
#include <cuda_runtime.h>
#include <cstdint>

__global__ void audit_rows(const uint4* src, const uint4* dst, int width,
                           const int* ids, int* errors) {
    unsigned e = static_cast<unsigned>(ids[blockIdx.y]);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= 256u) {
        if (i == 0) atomicAdd(errors, 1);
        return;
    }
    if (i >= width) return;
    uint4 a = src[e * width + i], b = dst[blockIdx.y * width + i];
    if ((a.x ^ b.x) | (a.y ^ b.y) | (a.z ^ b.z) | (a.w ^ b.w))
        atomicAdd(errors, 1);
}
extern "C" int audit13(const void* src, const void* dst, int bytes,
                       const int* ids, int count, int* errors, cudaStream_t s) {
    if (!src || !dst || !ids || !errors || count < 1 || count > 256 ||
        bytes <= 0 || bytes > (1<<20) || ((uintptr_t(src)|uintptr_t(dst)|bytes)&15))
        return -21;
    cudaPointerAttributes a{};
    cudaError_t e = cudaPointerGetAttributes(&a,src);
    if (e != cudaSuccess) return e;
    if (a.type != cudaMemoryTypeHost || !a.devicePointer) return -22;
    int w = bytes/16;
    audit_rows<<<dim3((w+255)/256, count),256,0,s>>>(
        static_cast<const uint4*>(a.devicePointer),static_cast<const uint4*>(dst),
        w,ids,errors);
    return cudaGetLastError();
}
