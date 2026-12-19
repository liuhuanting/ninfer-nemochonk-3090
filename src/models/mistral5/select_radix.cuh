#pragma once

// Bit-exact three-pass (11+11+10 bit) radix selection over the ordered score keys produced by
// sortable(). Adapted from Basalt-Ada's sdsa_topk.cuh: rows through 8192 keys are read once into
// registers, and every emit moves four contiguous keys per thread in increasing index order.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::mistral5::kernels::radix {

constexpr int kThreads = 1024;
constexpr int kHistBins = 2048;
constexpr int kChunkKeys = 8192;

struct Shared {
    std::uint32_t hist[kHistBins];
    std::int32_t wsum[32];
    std::int32_t wt[32];
    std::uint32_t thr_bin;
    std::uint32_t need;
    std::uint32_t eq_total;
};

__device__ __forceinline__ void hist_add_warp(std::uint32_t* hist, bool valid,
                                               std::uint32_t bin, int lane) {
    const std::uint32_t key = valid ? bin : 0xffffffffu;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const std::uint32_t peers = __match_any_sync(0xffffffffu, key);
#else
    std::uint32_t peers = 0xffffffffu;
#pragma unroll
    for (int bit = 0; bit < 32; ++bit) {
        const bool one = ((key >> bit) & 1u) != 0;
        const std::uint32_t mask = __ballot_sync(0xffffffffu, one);
        peers &= one ? mask : ~mask;
    }
#endif
    if (valid && lane == __ffs(static_cast<int>(peers)) - 1) {
        atomicAdd(&hist[bin], static_cast<std::uint32_t>(__popc(peers)));
    }
}

__device__ __forceinline__ void find_thr_bin_2048(Shared& sm, std::uint32_t want) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const int b0 = tid * 2, b1 = b0 + 1;
    const std::uint32_t c0 = sm.hist[b0], c1 = sm.hist[b1];
    std::uint32_t pair_above = c0 + c1;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other = __shfl_down_sync(0xffffffffu, pair_above, offset);
        if (lane + offset < 32) { pair_above += other; }
    }
    if (lane == 0) { sm.wsum[warp] = static_cast<std::int32_t>(pair_above); }
    __syncthreads();
    std::uint32_t warp_value = static_cast<std::uint32_t>(sm.wsum[lane]);
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other = __shfl_down_sync(0xffffffffu, warp_value, offset);
        if (lane + offset < 32) { warp_value += other; }
    }
    const std::uint32_t next = __shfl_sync(0xffffffffu, warp_value, warp < 31 ? warp + 1 : 31);
    const std::uint32_t higher_warps = warp < 31 ? next : 0u;
    const std::uint32_t above_b0 = pair_above + higher_warps;
    const std::uint32_t above_b1 = above_b0 - c0;
    const std::uint32_t strict_b1 = above_b1 - c1;
    if (above_b1 >= want && strict_b1 < want) {
        sm.thr_bin = static_cast<std::uint32_t>(b1);
        sm.need = want - strict_b1;
        sm.eq_total = c1;
    } else if (above_b0 >= want && above_b1 < want) {
        sm.thr_bin = static_cast<std::uint32_t>(b0);
        sm.need = want - above_b1;
        sm.eq_total = c0;
    }
    __syncthreads();
}

__device__ __forceinline__ void find_thr_bin_1024(Shared& sm, std::uint32_t want) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    const std::uint32_t count = sm.hist[tid];
    std::uint32_t above = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other = __shfl_down_sync(0xffffffffu, above, offset);
        if (lane + offset < 32) { above += other; }
    }
    if (lane == 0) { sm.wsum[warp] = static_cast<std::int32_t>(above); }
    __syncthreads();
    std::uint32_t warp_value = static_cast<std::uint32_t>(sm.wsum[lane]);
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const std::uint32_t other = __shfl_down_sync(0xffffffffu, warp_value, offset);
        if (lane + offset < 32) { warp_value += other; }
    }
    const std::uint32_t next = __shfl_sync(0xffffffffu, warp_value, warp < 31 ? warp + 1 : 31);
    const std::uint32_t higher_warps = warp < 31 ? next : 0u;
    const std::uint32_t at_or_above = above + higher_warps;
    const std::uint32_t strict_above = at_or_above - count;
    if (at_or_above >= want && strict_above < want) {
        sm.thr_bin = static_cast<std::uint32_t>(tid);
        sm.need = want - strict_above;
        sm.eq_total = count;
    }
    __syncthreads();
}

__device__ __forceinline__ int block_excl_scan(std::int32_t* scratch, int count, int& total) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31, warp = tid >> 5;
    int inclusive = count;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) { inclusive += other; }
    }
    if (lane == 31) { scratch[warp] = inclusive; }
    __syncthreads();
    int warp_value = scratch[lane];
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int other = __shfl_up_sync(0xffffffffu, warp_value, offset);
        if (lane >= offset) { warp_value += other; }
    }
    total = __shfl_sync(0xffffffffu, warp_value, 31);
    const int previous = __shfl_sync(0xffffffffu, warp_value, warp > 0 ? warp - 1 : 0);
    const int before = warp > 0 ? previous : 0;
    return before + inclusive - count;
}

__device__ __forceinline__ void load4(const unsigned* __restrict__ scores, std::int64_t i4,
                                      std::int64_t base, std::int64_t n, bool aligned16,
                                      std::uint32_t (&keys)[4], std::uint8_t& valid) {
    if (aligned16 && i4 < (n >> 2)) {
        const uint4 value = reinterpret_cast<const uint4*>(scores)[i4];
        keys[0] = value.x;
        keys[1] = value.y;
        keys[2] = value.z;
        keys[3] = value.w;
        valid = 0xfu;
        return;
    }
    valid = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (base + q < n) {
            keys[q] = scores[base + q];
            valid |= static_cast<std::uint8_t>(1u << q);
        } else {
            keys[q] = 0;
        }
    }
}

template <class Out>
__device__ __forceinline__ void emit_4x_ordered(Shared& sm, const std::uint32_t (&keys)[4],
                                                 std::uint8_t valid, std::int64_t base,
                                                 std::uint32_t threshold, std::uint32_t mask,
                                                 std::uint32_t want_ties, int& ties_taken,
                                                 int& out_base, Out out) {
    std::uint8_t above_mask = 0, tie_mask = 0;
    int ties = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((valid >> q) & 1u) {
            const std::uint32_t key = keys[q] & mask;
            if (key > threshold) {
                above_mask |= static_cast<std::uint8_t>(1u << q);
            } else if (key == threshold) {
                tie_mask |= static_cast<std::uint8_t>(1u << q);
                ++ties;
            }
        }
    }
    int all_ties = 0;
    const int tie_offset = block_excl_scan(sm.wt, ties, all_ties);
    std::uint8_t keep_mask = above_mask;
    int tie_at = ties_taken + tie_offset;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((tie_mask >> q) & 1u) {
            if (tie_at < static_cast<int>(want_ties)) {
                keep_mask |= static_cast<std::uint8_t>(1u << q);
            }
            ++tie_at;
        }
    }
    const int kept = __popc(static_cast<unsigned>(keep_mask));
    int total_kept = 0;
    const int out_offset = block_excl_scan(sm.wsum, kept, total_kept);
    int at = out_base + out_offset;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((keep_mask >> q) & 1u) { out(at++, base + q, keys[q]); }
    }
    ties_taken += all_ties;
    out_base += total_kept;
    __syncthreads();
}

// Single-read register-cached selection for n <= 8192 (eight keys per thread).
template <class Out>
__device__ void select_reg8k(Shared& sm, const unsigned* __restrict__ scores, int n,
                             std::uint32_t take, Out out) {
    if (take == 0) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    std::uint32_t keys0[4] = {}, keys1[4] = {};
    std::uint8_t valid0 = 0, valid1 = 0;
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(scores) & 15u) == 0;
    const int base0 = tid << 2;
    const int base1 = (tid + kThreads) << 2;
    load4(scores, tid, base0, n, aligned16, keys0, valid0);
    load4(scores, tid + kThreads, base1, n, aligned16, keys1, valid1);

    sm.hist[tid] = 0;
    sm.hist[tid + kThreads] = 0;
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool valid = ((valid0 >> q) & 1u) != 0;
        hist_add_warp(sm.hist, valid, valid ? keys0[q] >> 21 : 0, lane);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const bool valid = ((valid1 >> q) & 1u) != 0;
        hist_add_warp(sm.hist, valid, valid ? keys1[q] >> 21 : 0, lane);
    }
    __syncthreads();
    find_thr_bin_2048(sm, take);
    std::uint32_t prefix = sm.thr_bin << 21;
    std::uint32_t mask = 0xffe00000u;
    std::uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0;
        sm.hist[tid + kThreads] = 0;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool valid = ((valid0 >> q) & 1u) && ((keys0[q] & mask) == prefix);
            hist_add_warp(sm.hist, valid, valid ? (keys0[q] >> 10) & 0x7ffu : 0, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool valid = ((valid1 >> q) & 1u) && ((keys1[q] & mask) == prefix);
            hist_add_warp(sm.hist, valid, valid ? (keys1[q] >> 10) & 0x7ffu : 0, lane);
        }
        __syncthreads();
        find_thr_bin_2048(sm, want);
        prefix |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0;
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool valid = ((valid0 >> q) & 1u) && ((keys0[q] & mask) == prefix);
            hist_add_warp(sm.hist, valid, valid ? keys0[q] & 0x3ffu : 0, lane);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const bool valid = ((valid1 >> q) & 1u) && ((keys1[q] & mask) == prefix);
            hist_add_warp(sm.hist, valid, valid ? keys1[q] & 0x3ffu : 0, lane);
        }
        __syncthreads();
        find_thr_bin_1024(sm, want);
        prefix |= sm.thr_bin;
        mask = 0xffffffffu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    emit_4x_ordered(sm, keys0, valid0, base0, prefix, mask, want, ties_taken, out_base, out);
    if (n > 4096) {
        emit_4x_ordered(sm, keys1, valid1, base1, prefix, mask, want, ties_taken, out_base, out);
    }
}

// General three-pass selection over ordered keys, with four-key vector loads and ordered emit.
template <class Out>
__device__ void select(Shared& sm, const unsigned* __restrict__ scores, std::int64_t n,
                       std::uint32_t take, Out out) {
    if (take == 0) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(scores) & 15u) == 0;
    const auto scan_hist = [&](std::uint32_t current_mask, std::uint32_t current_prefix,
                               int shift, std::uint32_t bin_mask) {
        for (std::int64_t base = 0; base < n; base += 4 * kThreads) {
            const std::int64_t i4 = (base >> 2) + tid;
            const std::int64_t at = i4 << 2;
            std::uint32_t keys[4] = {};
            std::uint8_t valid = 0;
            load4(scores, i4, at, n, aligned16, keys, valid);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const bool ok = ((valid >> q) & 1u) && ((keys[q] & current_mask) == current_prefix);
                hist_add_warp(sm.hist, ok, ok ? (keys[q] >> shift) & bin_mask : 0, lane);
            }
        }
        __syncthreads();
    };

    sm.hist[tid] = 0;
    sm.hist[tid + kThreads] = 0;
    __syncthreads();
    scan_hist(0, 0, 21, 0x7ffu);
    find_thr_bin_2048(sm, take);
    std::uint32_t prefix = sm.thr_bin << 21;
    std::uint32_t mask = 0xffe00000u;
    std::uint32_t want = sm.need;

    if (want < sm.eq_total) {
        sm.hist[tid] = 0;
        sm.hist[tid + kThreads] = 0;
        __syncthreads();
        scan_hist(mask, prefix, 10, 0x7ffu);
        find_thr_bin_2048(sm, want);
        prefix |= sm.thr_bin << 10;
        mask |= 0x001ffc00u;
        want = sm.need;
    }

    if (want < sm.eq_total) {
        sm.hist[tid] = 0;
        __syncthreads();
        scan_hist(mask, prefix, 0, 0x3ffu);
        find_thr_bin_1024(sm, want);
        prefix |= sm.thr_bin;
        mask = 0xffffffffu;
        want = sm.need;
    }

    int ties_taken = 0, out_base = 0;
    for (std::int64_t base = 0; base < n; base += 4 * kThreads) {
        const std::int64_t i4 = (base >> 2) + tid;
        const std::int64_t at = i4 << 2;
        std::uint32_t keys[4] = {};
        std::uint8_t valid = 0;
        load4(scores, i4, at, n, aligned16, keys, valid);
        emit_4x_ordered(sm, keys, valid, at, prefix, mask, want, ties_taken, out_base, out);
    }
}

} // namespace ninfer::models::mistral5::kernels::radix
