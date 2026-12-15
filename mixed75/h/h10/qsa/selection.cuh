// Adapted from sfumato-ai/seppia 15e2794 src/kernels/attn/qsa_indexer.cu
// Copyright 2026 ScrapeGraphAI Inc. See SEPPiA-LICENSE
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
constexpr int k_topk_smem_eq_cap = 2048;
constexpr int k_fused_topk_nt = 512;
constexpr int k_fused_topk_nw = k_fused_topk_nt / 32;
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
