#include "core/mxfp4_rans_gpu.h"

#include "core/device.h"
#include "core/mxfp4_rans.h"

#include <cstdint>

namespace ninfer {
namespace {

constexpr int kWarps      = 8;
constexpr int kChunk      = 512;
constexpr int kWarpsV2    = 1;
constexpr int kRingV2     = 1024; // 2 x 512 uint16_t power-of-two double-buffered ring
constexpr int kHalfV2     = 512;

struct Tables {
    std::uint16_t scale_ends[256];
    std::uint16_t code_ends[5][16];
    std::uint8_t scale_lut[4096];
    std::uint8_t code_lut[5][4096];
    std::uint16_t renorm[kWarps][kChunk];
};

struct TablesV2 {
    std::uint16_t scale_ends[256];
    std::uint16_t code_ends[5][16];
    std::uint8_t seg_scales[kWarpsV2][kMxfp4RestartV2];
    std::uint16_t renorm[kWarpsV2][kRingV2];
};

__device__ __forceinline__ std::uint32_t symbol_of(const std::uint16_t* ends, int n,
                                                   std::uint32_t slot) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (slot < ends[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return std::uint32_t(lo);
}

struct Renorm {
    const std::uint16_t* words;
    const std::uint16_t* stop;
    std::uint16_t* chunk;
    std::uint32_t len = 0, pos = 0;
    int lane;

    __device__ void refill() {
        const std::uint32_t carry = len - pos;
        if (carry && lane < int(carry)) { chunk[lane] = chunk[pos + lane]; }
        __syncwarp();
        const std::uint32_t room = kChunk - carry;
        const std::uint32_t load =
            std::uint32_t(stop - words) < room ? std::uint32_t(stop - words) : room;
        for (std::uint32_t i = std::uint32_t(lane); i < load; i += 32) {
            chunk[carry + i] = words[i];
        }
        words += load;
        len = carry + load;
        pos = 0;
        __syncwarp();
    }
    __device__ void take(std::uint32_t& x, std::uint32_t* error) {
        const bool need     = x < kMxfp4RansLower;
        const unsigned mask = __ballot_sync(~0u, need);
        if (need) {
            const int at = __popc(mask & ((1u << lane) - 1));
            if (pos + std::uint32_t(at) < len) {
                x = (x << 16) | chunk[pos + at];
            } else {
                if (lane == 0) { atomicExch(error, 1u); }
                x = (x << 16) | (len ? chunk[len - 1] : 0u);
            }
        }
        pos += __popc(mask);
        if (pos + 32 > len && words < stop) { refill(); }
    }
    [[nodiscard]] __device__ bool drained() const { return words == stop && pos == len; }
};

// Double-buffered power-of-two ring buffer for NMR2 segment renorm streams.
// Never copies a carry tail and only calls __syncwarp() on half-buffer refills.
struct RenormV2 {
    const std::uint16_t* words;
    const std::uint16_t* stop;
    std::uint16_t* ring;
    std::uint32_t loaded = 0, consumed = 0;
    unsigned lane_lt;
    int lane;

    __device__ __forceinline__ void fill_at(std::uint32_t dst_off, std::uint32_t max_words) {
        const std::uint32_t rem  = std::uint32_t(stop - words);
        const std::uint32_t load = rem < max_words ? rem : max_words;
        if (((reinterpret_cast<std::uintptr_t>(words) & 3u) == 0u) && ((load & 1u) == 0u)) {
            const auto* w32 = reinterpret_cast<const std::uint32_t*>(words);
            auto* r32       = reinterpret_cast<std::uint32_t*>(ring + dst_off);
            const std::uint32_t pairs = load >> 1;
            for (std::uint32_t i = std::uint32_t(lane); i < pairs; i += 32) {
                r32[i] = w32[i];
            }
        } else {
            for (std::uint32_t i = std::uint32_t(lane); i < load; i += 32) {
                ring[dst_off + i] = words[i];
            }
        }
        words += load;
        loaded += load;
        __syncwarp();
    }
    __device__ __forceinline__ void init() { fill_at(0, kRingV2); }
    __device__ __forceinline__ void maybe_refill() {
        if (words < stop && (loaded - consumed) <= kHalfV2) {
            fill_at(loaded & (kRingV2 - 1u), kHalfV2);
        }
    }
    __device__ __forceinline__ void take(std::uint32_t& x, std::uint32_t* error) {
        const bool need     = x < kMxfp4RansLower;
        const unsigned mask = __ballot_sync(~0u, need);
        if (need) {
            const std::uint32_t at = consumed + std::uint32_t(__popc(mask & lane_lt));
            if (at < loaded) {
                x = (x << 16) | ring[at & (kRingV2 - 1u)];
            } else {
                if (lane == 0) { atomicExch(error, 1u); }
                x = (x << 16) | (loaded ? ring[(loaded - 1u) & (kRingV2 - 1u)] : 0u);
            }
        }
        consumed += std::uint32_t(__popc(mask));
    }
    [[nodiscard]] __device__ bool drained() const { return words == stop && consumed == loaded; }
};

__global__ void __launch_bounds__(kWarps * 32)
    mxfp4_rans_decode(const Mxfp4RansJob* jobs, std::uint32_t blocks_per_job,
                      std::uint32_t* error) {
    __shared__ Tables tables;
    __shared__ Mxfp4RansHeader header;
    const std::uint32_t job_index = blockIdx.x / blocks_per_job;
    const std::uint32_t part      = blockIdx.x % blocks_per_job;
    const Mxfp4RansJob job        = jobs[job_index];
    const int lane                = int(threadIdx.x) & 31;
    const int warp                = int(threadIdx.x) >> 5;
    const std::uint32_t segment   = part * kWarps + std::uint32_t(warp);
    auto* target                  = static_cast<std::uint8_t*>(job.target);
    const auto* source            = static_cast<const std::uint8_t*>(job.source);

    if (job.stored_bytes == job.raw_bytes) {
        const std::uint32_t total = blocks_per_job * blockDim.x;
        const std::uint32_t rank  = part * blockDim.x + threadIdx.x;
        const auto* in4           = reinterpret_cast<const uint4*>(source);
        auto* out4                = reinterpret_cast<uint4*>(target);
        const std::uint32_t words = job.raw_bytes / 16;
        for (std::uint32_t i = rank; i < words; i += total) { out4[i] = in4[i]; }
        for (std::uint32_t i = words * 16 + rank; i < job.raw_bytes + job.zero_tail; i += total) {
            target[i] = i < job.raw_bytes ? source[i] : 0;
        }
        return;
    }

    if (threadIdx.x < sizeof(header) / 4) {
        reinterpret_cast<std::uint32_t*>(&header)[threadIdx.x] =
            reinterpret_cast<const std::uint32_t*>(source)[threadIdx.x];
    }
    __syncthreads();
    const std::uint32_t nseg =
        header.restart == kMxfp4Restart ? header.blocks / kMxfp4Restart : 0;
    const bool valid = header.magic == kMxfp4RansMagic && header.size == job.stored_bytes &&
                       nseg != 0 && nseg <= kMxfp4MaxSegments &&
                       std::uint64_t(header.blocks) * kMxfp4BlockBytes == job.raw_bytes &&
                       header.offsets[nseg] == job.stored_bytes;
    if (!valid) {
        if (threadIdx.x == 0) { atomicExch(error, 1u); }
        return;
    }
    for (int i = int(threadIdx.x); i < 256; i += int(blockDim.x)) {
        tables.scale_ends[i] = header.scales[i];
    }
    for (int i = int(threadIdx.x); i < 80; i += int(blockDim.x)) {
        tables.code_ends[i / 16][i % 16] = header.code[i / 16][i % 16];
    }
    __syncthreads();
    for (int i = int(threadIdx.x); i < 4096; i += int(blockDim.x)) {
        tables.scale_lut[i] = std::uint8_t(symbol_of(tables.scale_ends, 256, std::uint32_t(i)));
    }
    for (int c = 0; c < 5; ++c) {
        for (int i = int(threadIdx.x); i < 4096; i += int(blockDim.x)) {
            tables.code_lut[c][i] =
                std::uint8_t(symbol_of(tables.code_ends[c], 16, std::uint32_t(i)));
        }
    }
    __syncthreads();

    if (segment < nseg) {
        const std::uint8_t* seg = source + header.offsets[segment];
        Renorm renorm{reinterpret_cast<const std::uint16_t*>(
                          seg + sizeof(std::uint32_t) * kMxfp4Lanes),
                      reinterpret_cast<const std::uint16_t*>(source + header.offsets[segment + 1]),
                      tables.renorm[warp], 0, 0, lane};
        renorm.refill();
        const auto* state_halves = reinterpret_cast<const std::uint16_t*>(seg);
        std::uint32_t x = state_halves[2 * lane] | (std::uint32_t(state_halves[2 * lane + 1]) << 16);
        std::uint8_t* out = target + std::size_t(segment) * kMxfp4SegmentBytes;
        for (std::uint32_t g = 0; g < kMxfp4Restart / kMxfp4Lanes; ++g) {
            const std::uint32_t slot = x & 4095;
            const std::uint32_t s    = tables.scale_lut[slot];
            const std::uint32_t lo   = s ? tables.scale_ends[s - 1] : 0;
            x = (x >> 12) * (tables.scale_ends[s] - lo) + slot - lo;
            renorm.take(x, error);
            out[(g * kMxfp4Lanes + lane) * kMxfp4BlockBytes] = std::uint8_t(s);
        }
        __syncwarp();
        for (std::uint32_t b = 0; b < kMxfp4Restart; ++b) {
            const int ctx             = mxfp4_context(out[b * kMxfp4BlockBytes]);
            const std::uint16_t* ends = tables.code_ends[ctx];
            const std::uint32_t slot  = x & 4095;
            const std::uint32_t s     = tables.code_lut[ctx][slot];
            const std::uint32_t lo    = s ? ends[s - 1] : 0;
            x = (x >> 12) * (ends[s] - lo) + slot - lo;
            renorm.take(x, error);
            const std::uint32_t high = __shfl_sync(~0u, s, (lane + 16) & 31);
            if (lane < 16) {
                out[b * kMxfp4BlockBytes + 1 + lane] = std::uint8_t(s | (high << 4));
            }
        }
        if (__ballot_sync(~0u, x != kMxfp4RansLower) != 0 || !renorm.drained()) {
            if (lane == 0) { atomicExch(error, 1u); }
        }
    }
    if (part == 0 && warp == 0) {
        for (std::uint32_t i = std::uint32_t(lane); i < job.zero_tail; i += kMxfp4Lanes) {
            target[job.raw_bytes + i] = 0;
        }
    }
}

__global__ void __launch_bounds__(kWarpsV2 * 32)
    mxfp4_rans_v2_decode(const Mxfp4RansJob* jobs, std::uint32_t blocks_per_job,
                         std::uint32_t* error) {
    __shared__ TablesV2 tables;
    const std::uint32_t job_index = blockIdx.x / blocks_per_job;
    const std::uint32_t part      = blockIdx.x % blocks_per_job;
    const Mxfp4RansJob job        = jobs[job_index];
    const int lane                = int(threadIdx.x) & 31;
    const int warp                = int(threadIdx.x) >> 5;
    const std::uint32_t segment   = part * kWarpsV2 + std::uint32_t(warp);
    auto* target                  = static_cast<std::uint8_t*>(job.target);
    const auto* source            = static_cast<const std::uint8_t*>(job.source);

    if (job.stored_bytes == job.raw_bytes) {
        const std::uint32_t total = blocks_per_job * blockDim.x;
        const std::uint32_t rank  = part * blockDim.x + threadIdx.x;
        const auto* in4           = reinterpret_cast<const uint4*>(source);
        auto* out4                = reinterpret_cast<uint4*>(target);
        const std::uint32_t words = job.raw_bytes / 16;
        for (std::uint32_t i = rank; i < words; i += total) { out4[i] = in4[i]; }
        for (std::uint32_t i = words * 16 + rank; i < job.raw_bytes + job.zero_tail; i += total) {
            target[i] = i < job.raw_bytes ? source[i] : 0;
        }
        return;
    }

    const auto* hdr_u32  = reinterpret_cast<const std::uint32_t*>(source);
    const auto* hdr_u16  = reinterpret_cast<const std::uint16_t*>(source + 16);
    const std::uint32_t h_magic   = hdr_u32[0];
    const std::uint32_t h_size    = hdr_u32[1];
    const std::uint32_t h_blocks  = hdr_u32[2];
    const std::uint32_t h_restart = hdr_u32[3];
    const std::uint32_t nseg      = h_restart == kMxfp4RestartV2 ? h_blocks / kMxfp4RestartV2 : 0;
    const auto* offsets =
        reinterpret_cast<const std::uint32_t*>(source + 16 + 512 + 160);
    const bool valid = job.stored_bytes >= sizeof(Mxfp4RansV2Header) &&
                       h_magic == kMxfp4RansV2Magic && h_size == job.stored_bytes &&
                       nseg != 0 && nseg <= kMxfp4MaxSegmentsV2 &&
                       std::uint64_t(h_blocks) * kMxfp4BlockBytes == job.raw_bytes &&
                       offsets[0] == sizeof(Mxfp4RansV2Header) &&
                       offsets[nseg] == job.stored_bytes;
    if (!valid) {
        if (threadIdx.x == 0) { atomicExch(error, 1u); }
        return;
    }

    // Cooperative load of compact CDF ends (zero 4096-entry LUT build!).
    for (int i = int(threadIdx.x); i < 256; i += int(blockDim.x)) {
        tables.scale_ends[i] = hdr_u16[i];
    }
    for (int i = int(threadIdx.x); i < 80; i += int(blockDim.x)) {
        tables.code_ends[i >> 4][i & 15] = hdr_u16[256 + i];
    }
    __syncthreads();

    if (segment < nseg) {
        const std::uint32_t seg_off = offsets[segment];
        const std::uint32_t seg_end = offsets[segment + 1];
        if (seg_end < seg_off + sizeof(std::uint32_t) * kMxfp4Lanes || ((seg_end - seg_off) & 1u)) {
            if (lane == 0) { atomicExch(error, 1u); }
            return;
        }
        const std::uint8_t* seg = source + seg_off;
        RenormV2 renorm{
            reinterpret_cast<const std::uint16_t*>(seg + sizeof(std::uint32_t) * kMxfp4Lanes),
            reinterpret_cast<const std::uint16_t*>(source + seg_end),
            tables.renorm[warp], 0, 0, (1u << lane) - 1u, lane};
        renorm.init();
        const auto* state_halves = reinterpret_cast<const std::uint16_t*>(seg);
        std::uint32_t x =
            state_halves[2 * lane] | (std::uint32_t(state_halves[2 * lane + 1]) << 16);
        std::uint8_t* seg_sc = tables.seg_scales[warp];
        std::uint8_t* out    = target + std::size_t(segment) * kMxfp4SegmentBytesV2;

        // 16 scale steps per lane using 8-step binary search directly on scale_ends[256].
        for (std::uint32_t g = 0; g < kMxfp4RestartV2 / kMxfp4Lanes; ++g) {
            renorm.maybe_refill();
            const std::uint32_t slot = x & 4095u;
            const std::uint32_t s    = symbol_of(tables.scale_ends, 256, slot);
            const std::uint32_t lo   = s ? tables.scale_ends[s - 1] : 0u;
            x = (x >> 12) * (tables.scale_ends[s] - lo) + slot - lo;
            renorm.take(x, error);
            seg_sc[g * kMxfp4Lanes + std::uint32_t(lane)] = std::uint8_t(s);
        }
        __syncwarp();

        // 512 nibble blocks per warp; compact 16-entry CDF thresholds cached in registers.
        int prev_ctx = -1;
        std::uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0;
        std::uint32_t e8 = 0, e9 = 0, e10 = 0, e11 = 0, e12 = 0, e13 = 0, e14 = 0;
        std::uint8_t* out_b = out;
        for (std::uint32_t b = 0; b < kMxfp4RestartV2; ++b, out_b += kMxfp4BlockBytes) {
            if ((b & 7u) == 0u) { renorm.maybe_refill(); }
            const std::uint8_t sc = seg_sc[b];
            const int ctx         = mxfp4_context(sc);
            if (ctx != prev_ctx) {
                const std::uint16_t* ce = tables.code_ends[ctx];
                e0 = ce[0]; e1 = ce[1]; e2 = ce[2]; e3 = ce[3];
                e4 = ce[4]; e5 = ce[5]; e6 = ce[6]; e7 = ce[7];
                e8 = ce[8]; e9 = ce[9]; e10 = ce[10]; e11 = ce[11];
                e12 = ce[12]; e13 = ce[13]; e14 = ce[14];
                prev_ctx = ctx;
            }
            const std::uint32_t slot = x & 4095u;
            // 4-level branchless register binary tree: yields (s, lo, hi) with zero SMEM reads.
            const bool r1          = slot >= e7;
            const std::uint32_t a0 = r1 ? e8  : e0, a1 = r1 ? e9  : e1, a2 = r1 ? e10 : e2;
            const std::uint32_t a3 = r1 ? e11 : e3, a4 = r1 ? e12 : e4, a5 = r1 ? e13 : e5;
            const std::uint32_t a6 = r1 ? e14 : e6;
            const std::uint32_t lo1 = r1 ? e7 : 0u;
            const std::uint32_t hi1 = r1 ? 4096u : e7;
            const bool r2          = slot >= a3;
            const std::uint32_t b0 = r2 ? a4 : a0, b1 = r2 ? a5 : a1, b2 = r2 ? a6 : a2;
            const std::uint32_t lo2 = r2 ? a3 : lo1;
            const std::uint32_t hi2 = r2 ? hi1 : a3;
            const bool r3          = slot >= b1;
            const std::uint32_t c0  = r3 ? b2 : b0;
            const std::uint32_t lo3 = r3 ? b1 : lo2;
            const std::uint32_t hi3 = r3 ? hi2 : b1;
            const bool r4          = slot >= c0;
            const std::uint32_t lo = r4 ? c0 : lo3;
            const std::uint32_t hi = r4 ? hi3 : c0;
            const std::uint32_t s  = (std::uint32_t(r1) << 3) | (std::uint32_t(r2) << 2) |
                                     (std::uint32_t(r3) << 1) | std::uint32_t(r4);
            x = (x >> 12) * (hi - lo) + slot - lo;
            renorm.take(x, error);
            const std::uint32_t high = __shfl_sync(~0u, s, (lane + 16) & 31);
            if (lane == 0) { *out_b = sc; }
            if (lane < 16) { out_b[1 + lane] = std::uint8_t(s | (high << 4)); }
        }
        if (__ballot_sync(~0u, x != kMxfp4RansLower) != 0 || !renorm.drained()) {
            if (lane == 0) { atomicExch(error, 1u); }
        }
    }
    if (part == 0 && warp == 0) {
        for (std::uint32_t i = std::uint32_t(lane); i < job.zero_tail; i += kMxfp4Lanes) {
            target[job.raw_bytes + i] = 0;
        }
    }
}

} // namespace

void mxfp4_rans_decode_gpu(const Mxfp4RansJob* jobs, std::uint32_t count,
                           std::uint32_t max_segments, std::uint32_t* error,
                           cudaStream_t stream) {
    if (count == 0) { return; }
    const std::uint32_t blocks_per_job =
        max_segments == 0 ? 1 : (max_segments + kWarps - 1) / kWarps;
    mxfp4_rans_decode<<<count * blocks_per_job, kWarps * 32, 0, stream>>>(
        jobs, blocks_per_job, error);
    CUDA_CHECK(cudaGetLastError());
}

void mxfp4_rans_v2_decode_gpu(const Mxfp4RansJob* jobs, std::uint32_t count,
                              std::uint32_t max_segments, std::uint32_t* error,
                              cudaStream_t stream) {
    if (count == 0) { return; }
    const std::uint32_t blocks_per_job =
        max_segments == 0 ? 1 : (max_segments + kWarpsV2 - 1) / kWarpsV2;
    mxfp4_rans_v2_decode<<<count * blocks_per_job, kWarpsV2 * 32, 0, stream>>>(
        jobs, blocks_per_job, error);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
