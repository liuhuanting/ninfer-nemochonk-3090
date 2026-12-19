#include "core/mxfp4_rans_gpu.h"

#include "core/device.h"
#include "core/mxfp4_rans.h"

#include <cstdint>

namespace ninfer {
namespace {

constexpr int kWarps = 8;

// One blob's decode tables, built cooperatively by the block and shared by its warps (each
// decodes another segment of the same blob): the CDF ends as stored, plus the 4096-slot
// inverse index of the 256-symbol scale alphabet. The five 16-symbol nibble alphabets are
// binary-searched over their ends instead, which keeps the whole set near 5 KiB and lets
// the device keep many blocks resident to hide the steps' latency.
struct Tables {
    std::uint16_t scale_ends[256];
    std::uint16_t code_ends[5][16];
    std::uint8_t scale_lut[4096];
};

__device__ std::uint32_t symbol_of(const std::uint16_t* ends, int n, std::uint32_t slot) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (slot < ends[mid]) { hi = mid; } else { lo = mid + 1; }
    }
    return std::uint32_t(lo);
}

// The renormalization half of one rANS step, shared by both alphabets: lanes consume words
// in ascending lane order (the CPU decoder's order) through one ballot and a prefix
// popcount. `words` is warp-uniform and advances by the ballot's popcount; reads clamp at
// `stop` and flag `error` rather than leaving the segment.
__device__ void renorm(std::uint32_t& x, const std::uint16_t*& words,
                       const std::uint16_t* stop, std::uint32_t* error, int lane) {
    const bool need     = x < kMxfp4RansLower;
    const unsigned mask = __ballot_sync(~0u, need);
    if (need) {
        const int at = __popc(mask & ((1u << lane) - 1));
        if (words + at < stop) {
            x = (x << 16) | words[at];
        } else {
            if (lane == 0) { atomicExch(error, 1u); }
            x = (x << 16) | (stop > words ? stop[-1] : 0u);
        }
    }
    words += __popc(mask);
    if (words > stop) { words = stop; }
}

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
        // Raw fallback: a verbatim copy, spread over this job's blocks.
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
    __syncthreads();

    if (segment < nseg) {
        const std::uint8_t* seg = source + header.offsets[segment];
        const std::uint16_t* words =
            reinterpret_cast<const std::uint16_t*>(seg + sizeof(std::uint32_t) * kMxfp4Lanes);
        const std::uint16_t* stop =
            reinterpret_cast<const std::uint16_t*>(source + header.offsets[segment + 1]);
        // Segment starts are only 2-byte aligned in the wire format: assemble the lane's
        // state from its two halves instead of loading a word.
        const auto* state_halves = reinterpret_cast<const std::uint16_t*>(seg);
        std::uint32_t x = state_halves[2 * lane] | (std::uint32_t(state_halves[2 * lane + 1]) << 16);
        std::uint8_t* out = target + std::size_t(segment) * kMxfp4SegmentBytes;
        // Scales first: 128 groups of 32 consecutive scales, this warp's lanes in order.
        for (std::uint32_t g = 0; g < kMxfp4Restart / kMxfp4Lanes; ++g) {
            const std::uint32_t slot = x & 4095;
            const std::uint32_t s    = tables.scale_lut[slot];
            const std::uint32_t lo   = s ? tables.scale_ends[s - 1] : 0;
            x = (x >> 12) * (tables.scale_ends[s] - lo) + slot - lo;
            renorm(x, words, stop, error, lane);
            out[(g * kMxfp4Lanes + lane) * kMxfp4BlockBytes] = std::uint8_t(s);
        }
        __syncwarp();
        // Then the blocks: lanes 0..15 the low nibbles in byte order, 16..31 the high
        // nibbles, packed through one shuffle. The block's scale byte (just written by this
        // warp, read back uniformly) selects the nibble alphabet.
        for (std::uint32_t b = 0; b < kMxfp4Restart; ++b) {
            const std::uint16_t* ends =
                tables.code_ends[mxfp4_context(out[b * kMxfp4BlockBytes])];
            const std::uint32_t slot = x & 4095;
            const std::uint32_t s    = symbol_of(ends, 16, slot);
            const std::uint32_t lo   = s ? ends[s - 1] : 0;
            x = (x >> 12) * (ends[s] - lo) + slot - lo;
            renorm(x, words, stop, error, lane);
            const std::uint32_t high = __shfl_sync(~0u, s, (lane + 16) & 31);
            if (lane < 16) {
                out[b * kMxfp4BlockBytes + 1 + lane] = std::uint8_t(s | (high << 4));
            }
        }
        if (__ballot_sync(~0u, x != kMxfp4RansLower) != 0 || words != stop) {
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

} // namespace ninfer
