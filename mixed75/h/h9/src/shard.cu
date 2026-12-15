// Turing FP16 paged index scoring. Each warp reads 16 compressed rows from
// one physical page. Full dot products and activation reduction in float.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
namespace m=nvcuda::wmma;
template<int ORDER>
__device__ float relu4(float4 f) {
 float a=fmaxf(0.f,f.x), b=fmaxf(0.f,f.y), c=fmaxf(0.f,f.z), d=fmaxf(0.f,f.w);
 if(ORDER==0)return (a+b)+(c+d);
 if(ORDER==1)return (a+c)+(b+d);
 return ((a+b)+c)+d;
}
template<int WARPS,int ORDER>
__global__ void pagewm(const half* q,const half* k,const int* table,const int* vis,float* out,int stride,int qr,int qh,int kb,int page,int rank){
 int w=threadIdx.x/32, lane=threadIdx.x&31;
 int idx=(blockIdx.x*WARPS+w)*16;
 int first=(idx/page*2+rank)*page+idx%page;
 if(idx>=stride)return;
 if(first>=vis[7])return;
 // 16 is a divisor of the page size. A final partial tile reads only its allocated page.
 int pp=table[first/page];
 const half* a=k+(int64_t)pp*kb+(first%page)*128;
 __shared__ __align__(32) float y[WARPS][16][40];
 m::fragment<m::accumulator,16,16,16,float> acc[2];
 m::fill_fragment(acc[0],0.f);m::fill_fragment(acc[1],0.f);
 #pragma unroll
 for(int i=0;i<128;i+=16){
    m::fragment<m::matrix_a,16,16,16,half,m::row_major> x;
    m::load_matrix_sync(x,a+i,128);
    #pragma unroll
    for(int j=0;j<2;++j){
        m::fragment<m::matrix_b,16,16,16,half,m::col_major> b;
        m::load_matrix_sync(b,q+j*4*qr+i,qh);
        m::mma_sync(acc[j],x,b,acc[j]);
    }
 }
 #pragma unroll
 for(int j=0;j<2;++j)m::store_matrix_sync(&y[w][0][j*16],acc[j],40,m::mem_row_major);
 __syncwarp();
 int r=lane&15;
 #pragma unroll
 for(int u=0;u<4;u++){
    int col=u*2+(lane>>4);
    float t=relu4<ORDER>(*reinterpret_cast<float4*>(&y[w][r][col*4]));
    if(first+r<vis[col])out[col*stride+idx+r]=t;
 }
}
extern "C" int run_page(const half* q,const half* k,const int* t,const int* v,float* out,int width,int qr,int qh,int kb,int pg,int w,int order,int rank,cudaStream_t s){
 if(pg%16 || qr!=qh*4 || qr%8 || qh%8 || kb%8 || width%16)return -1;
 #define LAUNCH(W,O) pagewm<W,O><<<(width+16*W-1)/(16*W),W*32,0,s>>>(q,k,t,v,out,width,qr,qh,kb,pg,rank)
 #define PICK(W) if(order==0){LAUNCH(W,0);}else if(order==1){LAUNCH(W,1);}else{LAUNCH(W,2);}
 if(w==2){PICK(2)}else if(w==4){PICK(4)}else if(w==8){PICK(8)}else{PICK(1)}
 return (int)cudaGetLastError();
}
#include <cub/block/block_radix_sort.cuh>
// Adapted from sfumato-ai/seppia 15e2794 src/kernels/attn/qsa_indexer.cu
// Copyright 2026 ScrapeGraphAI Inc. See SEPPiA-LICENSE
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstdint>
#include <cmath>
constexpr int k_qsa_max_top_blocks=512;
__device__ unsigned atomic_add_acq_rel(unsigned *p,unsigned v){
 return cuda::atomic_ref<unsigned,cuda::thread_scope_device>(*p).fetch_add(v,cuda::memory_order_acq_rel);
}
constexpr int k_topk_hist_bins = 2048;
constexpr int k_topk_smem_eq_cap = 2048;
constexpr int k_topk_multi_max_m = 16;
constexpr int k_fused_topk_nt = 512;
constexpr int k_fused_topk_nw = k_fused_topk_nt / 32;
constexpr int k_fused_max_parts = 16;
constexpr int k_fused_part_min_blocks = 16384;
constexpr std::size_t k_fused_done_bytes = 128;
constexpr std::size_t k_fused_aux_bytes_per_row =
    static_cast<std::size_t>(k_fused_max_parts) * k_qsa_max_top_blocks * sizeof(uint64_t);

static_assert(k_qsa_max_top_blocks <= k_fused_topk_nt);
static_assert(k_fused_topk_nw >= 10);
static_assert(k_topk_hist_bins % k_fused_topk_nt == 0);
static_assert(static_cast<std::size_t>(k_topk_multi_max_m) * sizeof(uint32_t) <=
              k_fused_done_bytes);
__device__ __forceinline__ uint32_t nonneg_score_key(float val) {
    return (val > 0.0f) ? __float_as_uint(val) : 0u;
}

__device__ __forceinline__ uint64_t pack_score_block(uint32_t key, int b) {
    return (static_cast<uint64_t>(key) << 32) | (0xFFFFFFFFu - static_cast<uint32_t>(b));
}

__device__ __forceinline__ int32_t unpack_block(uint64_t item) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(item));
}

template <bool k_global>
__device__ __forceinline__ uint64_t load_item_u64(const uint64_t* items, uint32_t idx) {
    return k_global ? __ldcg(items + idx) : items[idx];
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v), mask);
    const uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint32_t warp_suffix_sum_u32(uint32_t x, int lane) {
    uint32_t s = x;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, s, off);
        if (lane + off < 32) s += hi;
    }
    return s;
}

__device__ __forceinline__ void warp_emit_u64(bool pred, uint64_t item, uint32_t* counter,
                                              uint64_t* dst, uint32_t cap, int lane) {
    const uint32_t bal = __ballot_sync(0xFFFFFFFFu, pred);
    if (bal == 0u) return;
    const int leader = __ffs(bal) - 1;
    uint32_t pos = 0u;
    if (lane == leader) pos = atomicAdd(counter, static_cast<uint32_t>(__popc(bal)));
    pos = __shfl_sync(0xFFFFFFFFu, pos, leader);
    if (pred) {
        const uint32_t slot = pos + static_cast<uint32_t>(__popc(bal & ((1u << lane) - 1u)));
        if (slot < cap) dst[slot] = item;
    }
}

__device__ __forceinline__ void radix_select_bin_256(const uint32_t* hist, uint32_t* warp_buf,
                                                     uint32_t* meta, int max_bin, uint32_t prefix,
                                                     uint32_t mask, int shift, uint32_t bmask,
                                                     int tid, int warp, int lane) {
    uint32_t c = 0u;
    uint32_t s = 0u;
    if (warp < 8) {
        c = (tid <= max_bin) ? hist[tid] : 0u;
        s = warp_suffix_sum_u32(c, lane);
        if (lane == 0) warp_buf[warp] = s;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t rem = meta[2];
        uint32_t acc = 0u;
        uint32_t win_w = 8u;
        for (int w = 7; w >= 0; --w) {
            const uint32_t wc = warp_buf[w];
            if (acc + wc >= rem) {
                win_w = static_cast<uint32_t>(w);
                break;
            }
            acc += wc;
        }
        warp_buf[8] = win_w;
        warp_buf[9] = acc;
        if (win_w == 8u) {
            meta[0] = prefix;
            meta[1] = mask | (bmask << shift);
            meta[2] = (rem > acc) ? (rem - acc) : 0u;
        }
    }
    __syncthreads();
    if (warp == static_cast<int>(warp_buf[8])) {
        const uint32_t rem = meta[2];
        const uint32_t acc_w = warp_buf[9];
        const uint32_t s_above = s - c;
        __syncwarp();
        if (acc_w + s_above < rem && acc_w + s >= rem) {
            meta[0] = prefix | (static_cast<uint32_t>(tid) << shift);
            meta[1] = mask | (bmask << shift);
            meta[2] = rem - (acc_w + s_above);
        }
    }
    __syncthreads();
}

template <class T, bool Asc>
__device__ __forceinline__ void bitonic_sort_512(T* items, int pad_k, int tid) {
    constexpr T k_pad = Asc ? ~T{0} : T{0};
    auto shfl_xor_val = [](T v, int stride) -> T {
        if constexpr (sizeof(T) == 8) {
            return shfl_xor_u64(v, stride);
        } else {
            return __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        }
    };

    if (pad_k < 32) {
        for (int size = 2; size <= pad_k; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                if (tid < pad_k) {
                    const int j = tid ^ stride;
                    if (j > tid) {
                        const T a = items[tid];
                        const T b = items[j];
                        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
                        if ((want_asc && a > b) || (!want_asc && a < b)) {
                            items[tid] = b;
                            items[j] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        return;
    }

    T val = (tid < pad_k) ? items[tid] : k_pad;
#pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const T other = shfl_xor_val(val, stride);
            const bool want_min = want_asc ^ ((tid & stride) != 0);
            val = want_min ? (val < other ? val : other) : (val > other ? val : other);
        }
    }
    if (tid < pad_k) items[tid] = val;
    __syncthreads();

    for (int size = 64; size <= pad_k; size <<= 1) {
        const bool want_asc = Asc ? ((tid & size) == 0) : ((tid & size) != 0);
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            if (tid < pad_k) {
                const int j = tid ^ stride;
                if (j > tid) {
                    const T a = items[tid];
                    const T b = items[j];
                    if ((want_asc && a > b) || (!want_asc && a < b)) {
                        items[tid] = b;
                        items[j] = a;
                    }
                }
            }
            __syncthreads();
        }
        val = (tid < pad_k) ? items[tid] : k_pad;
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) {
            const T other = shfl_xor_val(val, stride);
            const bool want_min = want_asc ^ ((tid & stride) != 0);
            val = want_min ? (val < other ? val : other) : (val > other ? val : other);
        }
        if (tid < pad_k) items[tid] = val;
        __syncthreads();
    }
}

template <int BinsPerThread>
__device__ __forceinline__ void find_hist_thresh_512(const uint32_t* hist, uint32_t* warp_buf,
                                                     uint32_t* meta, int k, int tid, int warp,
                                                     int lane) {
    static_assert(BinsPerThread == 1 || BinsPerThread == 4);
    const int base = tid * BinsPerThread;
    uint32_t hs[BinsPerThread];
    uint32_t g = 0u;
#pragma unroll
    for (int e = 0; e < BinsPerThread; ++e) {
        hs[e] = hist[base + e];
        g += hs[e];
    }
    const uint32_t wsuf = warp_suffix_sum_u32(g, lane);
    if (lane == 0) warp_buf[warp] = wsuf;
    __syncthreads();

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = 0u;
        meta[3] = 0u;
        meta[4] = 0u;
        uint32_t acc = 0u;
        uint32_t win_w = static_cast<uint32_t>(k_fused_topk_nw);
        for (int w = k_fused_topk_nw - 1; w >= 0; --w) {
            const uint32_t wc = warp_buf[w];
            if (acc + wc >= static_cast<uint32_t>(k)) {
                win_w = static_cast<uint32_t>(w);
                break;
            }
            acc += wc;
        }
        meta[5] = win_w;
        meta[6] = acc;
    }
    __syncthreads();

    if (warp == static_cast<int>(meta[5])) {
        const uint32_t acc_w = meta[6];
        const uint32_t s_above = wsuf - g;
        if (acc_w + s_above < static_cast<uint32_t>(k) &&
            acc_w + wsuf >= static_cast<uint32_t>(k)) {
            uint32_t acc = acc_w + s_above;
            uint32_t tb = static_cast<uint32_t>(base);
            uint32_t eq_cnt = hs[0];
            if constexpr (BinsPerThread > 1) {
#pragma unroll
                for (int e = BinsPerThread - 1; e >= 0; --e) {
                    if (acc + hs[e] >= static_cast<uint32_t>(k)) {
                        tb = static_cast<uint32_t>(base + e);
                        eq_cnt = hs[e];
                        break;
                    }
                    acc += hs[e];
                }
            }
            meta[0] = tb;
            meta[1] = acc;
            meta[2] = eq_cnt;
            meta[3] = 0u;
            meta[4] = 0u;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void radix_select_slice_512(
    const float* __restrict__ score_row, int lo, int hi, int k, uint32_t* hist, uint64_t* top_items,
    uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    // SMEM WAR barrier: drain caller meta[] reads before thread 0 overwrites meta[0..3].
    __syncthreads();
    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k);
        meta[3] = 0u;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (int b = lo + tid; b < hi; b += k_fused_topk_nt) {
            const uint32_t key = nonneg_score_key(__ldg(score_row + b));
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, 255, prefix, mask, shift, 0xFFu, tid, warp,
                             lane);
    }

    const uint32_t thresh = meta[0];
    for (int base = lo; base < hi; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < hi);
        const uint32_t key = valid ? nonneg_score_key(__ldg(score_row + b)) : 0u;
        warp_emit_u64(valid && (key > thresh), pack_score_block(key, b), &meta[3], top_items,
                      static_cast<uint32_t>(k), lane);
    }
    __syncthreads();

    const uint32_t n_gt = meta[3] < static_cast<uint32_t>(k) ? meta[3] : static_cast<uint32_t>(k);
    const uint32_t need_eq = static_cast<uint32_t>(k) - n_gt;
    uint32_t eq_done = 0u;
    for (int base = lo; base < hi && eq_done < need_eq; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool is_eq = (b < hi && nonneg_score_key(__ldg(score_row + b)) == thresh);
        const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_rank = static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
        if (lane == 0) warp_buf[warp] = static_cast<uint32_t>(__popc(ballot));
        __syncthreads();

        uint32_t w_off = 0u;
        uint32_t chunk_total = 0u;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            const uint32_t wc = warp_buf[w];
            if (w < warp) w_off += wc;
            chunk_total += wc;
        }
        const uint32_t eq_rank = eq_done + w_off + lane_rank;
        if (is_eq && eq_rank < need_eq) top_items[n_gt + eq_rank] = pack_score_block(thresh, b);
        eq_done += chunk_total;
        __syncthreads();
    }
}

template <bool k_global, bool k_narrow_bin>
__device__ __forceinline__ void radix_select_u64_512(
    const uint64_t* items, uint32_t n_items, uint32_t tb, uint32_t n_gt, int k, uint32_t* hist,
    uint64_t* top_items, uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
    // SMEM WAR barrier: drain caller meta[] reads before thread 0 overwrites meta[0..3].
    __syncthreads();
    if constexpr (k_narrow_bin) {
        if (n_gt >= static_cast<uint32_t>(k)) return;
        const uint32_t need = static_cast<uint32_t>(k) - n_gt;
        if (n_items <= need) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
                top_items[n_gt + i] = load_item_u64<k_global>(items, i);
            }
            __syncthreads();
            return;
        }
        if (tid == 0) {
            meta[0] = tb << 20;
            meta[1] = 0xFFF00000u;
            meta[2] = need;
            meta[3] = n_gt;
        }
    } else {
        if (tid == 0) {
            meta[0] = 0u;
            meta[1] = 0u;
            meta[2] = static_cast<uint32_t>(k) - n_gt;
            meta[3] = n_gt;
        }
    }
    __syncthreads();

    constexpr int k_passes = k_narrow_bin ? 3 : 4;
    constexpr int k_shifts[4] = {k_narrow_bin ? 12 : 24, k_narrow_bin ? 4 : 16,
                                 k_narrow_bin ? 0 : 8, 0};
    constexpr uint32_t k_masks[4] = {0xFFu, 0xFFu, k_narrow_bin ? 0x0Fu : 0xFFu, 0xFFu};
    constexpr int k_max_bins[4] = {255, 255, k_narrow_bin ? 15 : 255, 255};

    for (int pass = 0; pass < k_passes; ++pass) {
        const int shift = k_shifts[pass];
        const uint32_t bmask = k_masks[pass];
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
            const uint64_t it = load_item_u64<k_global>(items, i);
            if (!k_global || it != 0ULL) {
                const uint32_t hi = static_cast<uint32_t>(it >> 32);
                if ((hi & mask) == prefix) atomicAdd(&hist[(hi >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, k_max_bins[pass], prefix, mask, shift, bmask,
                             tid, warp, lane);
    }

    const uint32_t thresh_hi = meta[0];
    for (uint32_t base = 0u; base < n_items; base += k_fused_topk_nt) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const uint64_t it = (i < n_items) ? load_item_u64<k_global>(items, i) : 0ULL;
        const bool is_gt = (it != 0ULL) && (static_cast<uint32_t>(it >> 32) > thresh_hi);
        warp_emit_u64(is_gt, it, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    }
    __syncthreads();

    const uint32_t filled = meta[3];
    if (filled >= static_cast<uint32_t>(k)) return;

    if (tid == 0) {
        meta[0] = 0u;
        meta[1] = 0u;
        meta[2] = static_cast<uint32_t>(k) - filled;
    }
    __syncthreads();

    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();

        const uint32_t prefix = meta[0];
        const uint32_t mask = meta[1];
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_items; i += k_fused_topk_nt) {
            const uint64_t it = load_item_u64<k_global>(items, i);
            if ((!k_global || it != 0ULL) && static_cast<uint32_t>(it >> 32) == thresh_hi) {
                const uint32_t lo = static_cast<uint32_t>(it);
                if ((lo & mask) == prefix) atomicAdd(&hist[(lo >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        radix_select_bin_256(hist, warp_buf, meta, 255, prefix, mask, shift, 0xFFu, tid, warp,
                             lane);
    }

    const uint32_t thresh_lo = meta[0];
    for (uint32_t base = 0u; base < n_items; base += k_fused_topk_nt) {
        const uint32_t i = base + static_cast<uint32_t>(tid);
        const uint64_t it = (i < n_items) ? load_item_u64<k_global>(items, i) : 0ULL;
        const bool take = (it != 0ULL) && (static_cast<uint32_t>(it >> 32) == thresh_hi) &&
                          (static_cast<uint32_t>(it) >= thresh_lo);
        warp_emit_u64(take, it, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    }
    __syncthreads();
}

__device__ __forceinline__ void finish_cand_eq_512(uint64_t* cand_eq, uint64_t* top_items,
                                                   uint32_t* hist, uint32_t* warp_buf,
                                                   uint32_t* meta, int k, int tid, int warp,
                                                   int lane) {
    const uint32_t n_gt = meta[3] < static_cast<uint32_t>(k) ? meta[3] : static_cast<uint32_t>(k);
    const uint32_t n_eq = meta[4] < static_cast<uint32_t>(k_topk_smem_eq_cap)
                              ? meta[4]
                              : static_cast<uint32_t>(k_topk_smem_eq_cap);
    const uint32_t need = static_cast<uint32_t>(k) - n_gt;
    if (need == 0u) return;
    if (n_eq <= need) {
        for (uint32_t i = static_cast<uint32_t>(tid); i < n_eq; i += k_fused_topk_nt) {
            top_items[n_gt + i] = cand_eq[i];
        }
        __syncthreads();
        return;
    }
    if (n_eq <= static_cast<uint32_t>(k_fused_topk_nt)) {
        int pad_eq = 1;
        while (pad_eq < static_cast<int>(n_eq)) pad_eq <<= 1;
        if (tid >= static_cast<int>(n_eq) && tid < pad_eq) cand_eq[tid] = 0ULL;
        __syncthreads();
        bitonic_sort_512<uint64_t, false>(cand_eq, pad_eq, tid);
        if (static_cast<uint32_t>(tid) < need) {
            top_items[n_gt + static_cast<uint32_t>(tid)] = cand_eq[tid];
        }
        __syncthreads();
        return;
    }
    radix_select_u64_512<false, false>(cand_eq, n_eq, 0u, n_gt, k, hist, top_items, warp_buf, meta,
                                       tid, warp, lane);
}

__device__ __forceinline__ void emit_bin_cand_512(bool valid, uint32_t bin, uint32_t tb,
                                                  uint64_t item, uint32_t* meta,
                                                  uint64_t* top_items, uint64_t* cand_eq, int k,
                                                  int lane) {
    warp_emit_u64(valid && (bin > tb), item, &meta[3], top_items, static_cast<uint32_t>(k), lane);
    warp_emit_u64(valid && (bin == tb), item, &meta[4], cand_eq,
                  static_cast<uint32_t>(k_topk_smem_eq_cap), lane);
}

__device__ __forceinline__ void select_slice_unsorted_512(
    const float* __restrict__ score_row, int lo, int hi, int k, uint32_t* hist, uint64_t* top_items,
    uint64_t* cand_eq, uint32_t* warp_buf, uint32_t* meta, int tid, int warp, int lane) {
#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }

    const bool aligned4 = (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u;
    const int lo4 = aligned4 ? ((lo + 3) & ~3) : hi;
    const int hi4 = aligned4 ? (hi & ~3) : hi;
    const int head_end = (lo4 < hi) ? lo4 : hi;

    float lmax = 0.0f;
    for (int b = lo + tid; b < head_end; b += k_fused_topk_nt) {
        lmax = fmaxf(lmax, __ldg(score_row + b));
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int i = tid; i < vec_iters; i += k_fused_topk_nt) {
            const float4 v = __ldg(row4 + i);
            lmax = fmaxf(lmax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        for (int b = hi4 + tid; b < hi; b += k_fused_topk_nt) {
            lmax = fmaxf(lmax, __ldg(score_row + b));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) warp_buf[warp] = __float_as_uint(lmax);
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            gm = fmaxf(gm, __uint_as_float(warp_buf[w]));
        }
        meta[6] = __float_as_uint(gm > 0.0f ? (2046.0f / gm) : 0.0f);
    }
    __syncthreads();

    const float scale = __uint_as_float(meta[6]);
    if (scale <= 0.0f) {
        if (tid < k) {
            const int b = lo + tid;
            top_items[tid] = (b < hi) ? pack_score_block(0u, b) : 0ULL;
        }
        __syncthreads();
        return;
    }

    auto lin_bin = [&](float val) -> uint32_t {
        if (val <= 0.0f) return 0u;
        const int b = __float2int_rz(val * scale);
        return static_cast<uint32_t>(b < 1 ? 1 : (b > 2047 ? 2047 : b));
    };

    uint32_t zero_cnt = 0u;
    auto hist_add = [&](float val) {
        const uint32_t bin = lin_bin(val);
        if (bin != 0u) atomicAdd(&hist[bin], 1u);
        else ++zero_cnt;
    };
    for (int b = lo + tid; b < head_end; b += k_fused_topk_nt) {
        hist_add(__ldg(score_row + b));
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int i = tid; i < vec_iters; i += k_fused_topk_nt) {
            const float4 v = __ldg(row4 + i);
            hist_add(v.x);
            hist_add(v.y);
            hist_add(v.z);
            hist_add(v.w);
        }
        for (int b = hi4 + tid; b < hi; b += k_fused_topk_nt) {
            hist_add(__ldg(score_row + b));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt != 0u) atomicAdd(&hist[0], zero_cnt);
    __syncthreads();

    find_hist_thresh_512<4>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];
    if (meta[2] > static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        radix_select_slice_512(score_row, lo, hi, k, hist, top_items, warp_buf, meta, tid, warp,
                               lane);
        return;
    }

    auto emit_val = [&](float val, int b, bool valid) {
        const uint32_t key = valid ? nonneg_score_key(val) : 0u;
        const uint32_t bin = valid ? lin_bin(val) : 0u;
        emit_bin_cand_512(valid, bin, tb, pack_score_block(key, b), meta, top_items, cand_eq, k,
                          lane);
    };

    for (int base = lo; base < head_end; base += k_fused_topk_nt) {
        const int b = base + tid;
        const bool valid = (b < head_end);
        emit_val(valid ? __ldg(score_row + b) : 0.0f, b, valid);
    }
    if (hi4 > lo4) {
        const auto* const row4 = reinterpret_cast<const float4*>(score_row + lo4);
        const int vec_iters = (hi4 - lo4) >> 2;
        for (int base = 0; base < vec_iters; base += k_fused_topk_nt) {
            const int i = base + tid;
            const bool valid = (i < vec_iters);
            const float4 v = valid ? __ldg(row4 + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const int b0 = lo4 + (i << 2);
            emit_val(v.x, b0, valid);
            emit_val(v.y, b0 + 1, valid);
            emit_val(v.z, b0 + 2, valid);
            emit_val(v.w, b0 + 3, valid);
        }
        for (int base = hi4; base < hi; base += k_fused_topk_nt) {
            const int b = base + tid;
            const bool valid = (b < hi);
            emit_val(valid ? __ldg(score_row + b) : 0.0f, b, valid);
        }
    }
    __syncthreads();
    finish_cand_eq_512(cand_eq, top_items, hist, warp_buf, meta, k, tid, warp, lane);
}

__device__ __forceinline__ void finalize_topk_out_512(uint64_t* top_items, uint32_t* blk_scratch,
                                                      int32_t* out_row, int k, int top_blocks,
                                                      bool sort_output, int tid) {
    int pad_k = 1;
    while (pad_k < k) pad_k <<= 1;
    if (sort_output) {
        if (tid >= k && tid < pad_k) top_items[tid] = 0ULL;
        __syncthreads();
        bitonic_sort_512<uint64_t, false>(top_items, pad_k, tid);
        if (tid < top_blocks) out_row[tid] = unpack_block(top_items[tid]);
        return;
    }
    if (tid < pad_k) {
        blk_scratch[tid] =
            (tid < k) ? static_cast<uint32_t>(unpack_block(top_items[tid])) : 0xFFFFFFFFu;
    }
    __syncthreads();
    bitonic_sort_512<uint32_t, true>(blk_scratch, pad_k, tid);
    if (tid < top_blocks) out_row[tid] = static_cast<int32_t>(blk_scratch[tid]);
}

__device__ __forceinline__ bool select_small_512(const float* __restrict__ score_row, int n_blocks,
                                                 int k, int top_blocks, bool sort_output,
                                                 int32_t* __restrict__ out_row, uint32_t* hist,
                                                 uint64_t* top_items, uint64_t* cand_eq,
                                                 uint32_t* warp_buf, uint32_t* meta, int tid,
                                                 int warp, int lane) {
    hist[tid] = 0u;

    const int b_base = tid * 4;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float lmax = 0.0f;
    if (b_base + 3 < n_blocks && (reinterpret_cast<uintptr_t>(score_row) & 15u) == 0u) {
        const float4 f4 = __ldg(reinterpret_cast<const float4*>(score_row + b_base));
        v[0] = f4.x;
        v[1] = f4.y;
        v[2] = f4.z;
        v[3] = f4.w;
        lmax = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    } else {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b_base + u;
            if (b < n_blocks) {
                const float val = __ldg(score_row + b);
                v[u] = val;
                lmax = fmaxf(lmax, val);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
    }
    if (lane == 0) warp_buf[warp] = __float_as_uint(lmax);
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
#pragma unroll
        for (int w = 0; w < k_fused_topk_nw; ++w) {
            gm = fmaxf(gm, __uint_as_float(warp_buf[w]));
        }
        meta[6] = __float_as_uint(gm > 0.0f ? (510.0f / gm) : 0.0f);
    }
    __syncthreads();

    const float scale = __uint_as_float(meta[6]);
    if (scale <= 0.0f) {
        if (!sort_output) {
            if (tid < top_blocks) out_row[tid] = (tid < k) ? tid : -1;
            return true;
        }
        if (tid < k) top_items[tid] = pack_score_block(0u, tid);
        __syncthreads();
        return false;
    }

    auto lin_bin = [&](float val) -> uint32_t {
        if (val <= 0.0f) return 0u;
        const int b = __float2int_rz(val * scale);
        return static_cast<uint32_t>(b < 1 ? 1 : (b > 511 ? 511 : b));
    };

    uint32_t zero_cnt = 0u;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int b = b_base + u;
        if (b < n_blocks) {
            const uint32_t bin = lin_bin(v[u]);
            if (bin != 0u) atomicAdd(&hist[bin], 1u);
            else ++zero_cnt;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        zero_cnt += __shfl_xor_sync(0xFFFFFFFFu, zero_cnt, off);
    }
    if (lane == 0 && zero_cnt != 0u) atomicAdd(&hist[0], zero_cnt);
    __syncthreads();

    find_hist_thresh_512<1>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];

    if (!sort_output && meta[2] <= static_cast<uint32_t>(k_fused_topk_nt)) {
        const uint32_t n_gt = meta[1];
        const uint32_t n_eq_tot = meta[2];
        const uint32_t need = static_cast<uint32_t>(k) - n_gt;
        uint64_t thresh_item = 0ULL;
        if (n_eq_tot > need) {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = b_base + u;
                const bool valid = (b < n_blocks);
                const uint32_t bin = valid ? lin_bin(v[u]) : 0u;
                const uint32_t key = valid ? nonneg_score_key(v[u]) : 0u;
                warp_emit_u64(valid && (bin == tb), pack_score_block(key, b), &meta[4], cand_eq,
                              static_cast<uint32_t>(k_fused_topk_nt), lane);
            }
            __syncthreads();
            int pad_eq = 1;
            while (pad_eq < static_cast<int>(n_eq_tot)) pad_eq <<= 1;
            if (tid >= static_cast<int>(n_eq_tot) && tid < pad_eq) cand_eq[tid] = 0ULL;
            __syncthreads();
            bitonic_sort_512<uint64_t, false>(cand_eq, pad_eq, tid);
            thresh_item = cand_eq[need - 1u];
        }

        bool take[4];
        uint32_t cnt = 0u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int b = b_base + u;
            const bool valid = (b < n_blocks);
            bool t = false;
            if (valid) {
                const uint32_t bin = lin_bin(v[u]);
                if (bin > tb) {
                    t = true;
                } else if (bin == tb) {
                    t = (n_eq_tot <= need) ||
                        (pack_score_block(nonneg_score_key(v[u]), b) >= thresh_item);
                }
            }
            take[u] = t;
            cnt += t ? 1u : 0u;
        }

        uint32_t wscan = cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t lo = __shfl_up_sync(0xFFFFFFFFu, wscan, off);
            if (lane >= off) wscan += lo;
        }
        if (lane == 31) warp_buf[warp] = wscan;
        __syncthreads();

        if (warp == 0) {
            const uint32_t my_wt = (lane < k_fused_topk_nw) ? warp_buf[lane] : 0u;
            uint32_t wt = my_wt;
#pragma unroll
            for (int off = 1; off < k_fused_topk_nw; off <<= 1) {
                const uint32_t lo = __shfl_up_sync(0xFFFFFFFFu, wt, off);
                if (lane >= off) wt += lo;
            }
            if (lane < k_fused_topk_nw) warp_buf[lane] = wt - my_wt;
        }
        __syncthreads();

        uint32_t dst = warp_buf[warp] + (wscan - cnt);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (take[u] && dst < static_cast<uint32_t>(top_blocks)) {
                out_row[dst++] = b_base + u;
            }
        }
        return true;
    }

#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int b = b_base + u;
        const bool valid = (b < n_blocks);
        const uint32_t key = valid ? nonneg_score_key(v[u]) : 0u;
        const uint32_t bin = valid ? lin_bin(v[u]) : 0u;
        emit_bin_cand_512(valid, bin, tb, pack_score_block(key, b), meta, top_items, cand_eq, k,
                          lane);
    }
    __syncthreads();
    finish_cand_eq_512(cand_eq, top_items, hist, warp_buf, meta, k, tid, warp, lane);
    return false;
}

__global__ void __launch_bounds__(k_fused_topk_nt, 2)
qsa_select_topk_fused_kernel(const float* __restrict__ scores, int compress_ratio, int top_blocks,
                             int64_t pos0_val, const int* __restrict__ pos_dev, int max_blocks,
                             char* __restrict__ aux_base, uint32_t* __restrict__ done_ctas,
                             uint64_t* __restrict__ selected_blocks,
                             int32_t* __restrict__ selected_counts, int rank, int page) {
    __shared__ uint32_t hist[k_topk_hist_bins];
    __shared__ uint64_t top_items[k_qsa_max_top_blocks];
    __shared__ uint64_t cand_eq[k_topk_smem_eq_cap];
    __shared__ uint32_t warp_buf[k_fused_topk_nw];
    __shared__ uint32_t meta[8];

    const int p = static_cast<int>(blockIdx.x);
    const int parts = static_cast<int>(gridDim.x);
    const int mi = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int v=pos_dev[mi]; const int n_vis=v/(2*page)*page+min(page,max(v%(2*page)-rank*page,0));
    const int n_blocks = n_vis < max_blocks ? static_cast<int>(n_vis) : max_blocks;
    const int k = n_blocks < top_blocks ? n_blocks : top_blocks;

    const int eff_parts =
        (n_blocks <= k_fused_part_min_blocks || parts <= 1 || aux_base == nullptr ||
         done_ctas == nullptr)
            ? 1
            : min(parts,
                  max(2, __float2int_rn(sqrtf(static_cast<float>(n_blocks) * (1.0f / 512.0f)))));
    if (p >= eff_parts) return;

    const float* const score_row = scores + static_cast<std::size_t>(mi) * max_blocks;
    uint64_t* const out_row = selected_blocks + static_cast<std::size_t>(mi) * top_blocks;


    if (eff_parts == 1) {
        if(n_blocks<=512){
          out_row[tid]=tid<k? pack_score_block(nonneg_score_key(score_row[tid]),(2*(tid/page)+rank)*page+tid%page) : 0ULL;
          return;
        }
        select_slice_unsorted_512(score_row,0,n_blocks,512,hist,top_items,cand_eq,warp_buf,meta,tid,warp,lane);
    __syncthreads();
    uint64_t item=top_items[tid];
    int x=unpack_block(item);
    int id=(2*(x/page)+rank)*page+x%page;
    out_row[tid]=pack_score_block(item>>32,id);

        return;
    }
    const int chunk = (n_blocks + eff_parts - 1) / eff_parts;
    const int lo = p * chunk;
    const int hi = (lo + chunk < n_blocks) ? (lo + chunk) : n_blocks;
    const int len = (hi > lo) ? (hi - lo) : 0;

    auto* const row_parts = reinterpret_cast<uint64_t*>(
        aux_base + static_cast<std::size_t>(mi) * k_fused_aux_bytes_per_row);
    uint64_t* const my_part = row_parts + static_cast<std::size_t>(p) * k;

    if (len <= k) {
        if (tid < k) {
            const uint64_t it =
                (tid < len)
                    ? pack_score_block(nonneg_score_key(__ldg(score_row + lo + tid)), lo + tid)
                    : 0ULL;
            __stcg(my_part + tid, it);
        }
    } else {
        select_slice_unsorted_512(score_row, lo, hi, k, hist, top_items, cand_eq, warp_buf, meta,
                                  tid, warp, lane);
        if (tid < k) __stcg(my_part + tid, top_items[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        // GPU-scope acq_rel orders all __stcg writes to row_parts before the final CTA's __ldcg merge.
        const uint32_t done = atomic_add_acq_rel(&done_ctas[mi], 1u);
        meta[7] = (done + 1u == static_cast<uint32_t>(eff_parts)) ? 1u : 0u;
    }
    __syncthreads();
    if (meta[7] == 0u) return;

    if (tid == 0 && selected_counts != nullptr) selected_counts[mi] = k;
    const int total_cands = eff_parts * k;

#pragma unroll
    for (int i = 0; i < k_topk_hist_bins / k_fused_topk_nt; ++i) {
        hist[tid + i * k_fused_topk_nt] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < total_cands; i += k_fused_topk_nt) {
        const uint64_t it = __ldcg(row_parts + i);
        if (it != 0ULL) atomicAdd(&hist[(static_cast<uint32_t>(it >> 52)) & 0x7FFu], 1u);
    }
    __syncthreads();

    find_hist_thresh_512<4>(hist, warp_buf, meta, k, tid, warp, lane);
    const uint32_t tb = meta[0];
    if (meta[2] > static_cast<uint32_t>(k_topk_smem_eq_cap)) {
        radix_select_u64_512<true, false>(row_parts, static_cast<uint32_t>(total_cands), 0u, 0u, k,
                                          hist, top_items, warp_buf, meta, tid, warp, lane);
    } else {
        for (int base = 0; base < total_cands; base += k_fused_topk_nt) {
            const int i = base + tid;
            const uint64_t it = (i < total_cands) ? __ldcg(row_parts + i) : 0ULL;
            emit_bin_cand_512(it != 0ULL, (static_cast<uint32_t>(it >> 52)) & 0x7FFu, tb, it, meta,
                              top_items, cand_eq, k, lane);
        }
        __syncthreads();
        const uint32_t n_eq = meta[4] < static_cast<uint32_t>(k_topk_smem_eq_cap)
                                  ? meta[4]
                                  : static_cast<uint32_t>(k_topk_smem_eq_cap);
        radix_select_u64_512<false, true>(cand_eq, n_eq, tb, meta[3], k, hist, top_items,
                                          warp_buf, meta, tid, warp, lane);
    }

    __syncthreads();
    uint64_t item=top_items[tid];
    int x=unpack_block(item);
    int id=(2*(x/page)+rank)*page+x%page;
    out_row[tid]=pack_score_block(item>>32,id);

}
extern "C" int selectShard(float*s,int*v,uint64_t*o,char*buf,int stride,int rank,int page,cudaStream_t st) {
 qsa_select_topk_fused_kernel<<<dim3(16,8),512,0,st>>>(s,4,512,0,v,stride,buf+128,(unsigned*)buf,o,nullptr,rank,page);
 return cudaPeekAtLastError();
}
__global__ void m512(const uint64_t* keys,int* out) {
    using Sort=cub::BlockRadixSort<uint64_t,512,2>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ uint32_t ids[512];
    int i=threadIdx.x;
    int idx=blockIdx.x*512+i;
    uint64_t pair[2]={keys[idx],keys[4096+idx]};
    Sort(tmp).SortDescendingBlockedToStriped(pair);
    ids[i]=uint32_t(unpack_block(pair[0]));
    __syncthreads();
    bitonic_sort_512<uint32_t,true>(ids,512,i);
    out[idx]=int(ids[i]);
}
extern "C" int mergeShard(uint64_t*keys,int*o,cudaStream_t st){
 m512<<<8,512,0,st>>>(keys,o);
 return cudaPeekAtLastError();
}
