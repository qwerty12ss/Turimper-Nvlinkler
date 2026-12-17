// H14 route14.cu supplies 40 rows of 1792 ints with the physical->logical
// permutation at offsets 0:256. Never re-index a previously resident row.
#include <cuda_runtime.h>
#include <cstdint>
#include <initializer_list>

namespace scales15 {
struct Layer {
    const uint4 *host13, *host2;
    uint4 *device13, *device2;
    int offset, count;
};
struct Plan { Layer layers[40]; };
static_assert(sizeof(Plan) == 1600);

template<int width>
__device__ __forceinline__ void fetch(uint4 *dst, const uint4 *src, int i, int e) {
    #pragma unroll
    for (int j=0; j<width; j+=128) {
        int col = j + threadIdx.x;
        dst[i*width + col] = src[e*width + col];
    }
}
__global__ void repair(const __grid_constant__ Plan plan, const int *order) {
    int l = blockIdx.y, i = blockIdx.x;
    const auto &layer = plan.layers[l];
    if (unsigned(i-layer.offset) < unsigned(layer.count)) return;
    int e = order[l*1792+i];
    fetch<1024>(layer.device13, layer.host13, i, e);
    fetch<512>(layer.device2, layer.host2, i, e);
}
} // namespace scales15
using namespace scales15;

// Called before mutating any data. Pinned CPU and device storage are held
// by the engine for the entire lifetime of the pool.
extern "C" __attribute__((visibility("default"))) int prepare15(Plan* plan) {
    int n = 0;
    for (auto &layer: plan->layers) {
        if (layer.offset<0 || layer.count<1 || layer.count>256 ||
            layer.offset>256-layer.count) return -1;
        n += layer.count;
        for (auto slot: {&layer.host13, &layer.host2}) {
            cudaPointerAttributes a{};
            auto status = cudaPointerGetAttributes(&a,*slot);
            if (status != cudaSuccess) return int(status);
            if (a.type != cudaMemoryTypeHost || !a.devicePointer) return -2;
            *slot = static_cast<const uint4*>(a.devicePointer);
        }
    }
    return n == 6912 ? 0 : -3;
}
extern "C" __attribute__((visibility("default"))) int repair15(const Plan* plan, const int* order, cudaStream_t stream) {
    repair<<<dim3(256,40),128,0,stream>>>(*plan,order);
    return int(cudaGetLastError());
}
