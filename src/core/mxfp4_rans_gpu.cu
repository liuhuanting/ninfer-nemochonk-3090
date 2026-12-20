#include "core/mxfp4_rans_gpu.h"

#include "core/device.h"
#include "core/mxfp4_rans.h"

#include <cstdint>

namespace ninfer {
namespace {

constexpr int kWarps       = 4;
constexpr int kChunk       = 256; // renormalization words a warp stages in shared memory
constexpr int kChunkBytes  = kChunk * 2;

// One blob's decode tables, built cooperatively by the block and shared by its warps (each
// decodes another segment of the same blob): the CDF ends as stored, the 4096-slot inverse
// indices of every alphabet, and one renormalization chunk a warp. A segment is 4,224
// serial steps in a warp, so the step latency is the whole game at narrow batch sizes:
// every table lookup and renormalization word comes from shared memory, never global.
struct Tables {
    std::uint16_t scale_ends[256];
    std::uint16_t code_ends[5][16];
    std::uint8_t scale_lut[4096];
    std::uint8_t code_lut[5][4096];
    // Each warp's two segments' contexts, two a byte (the scale bytes themselves go
    // straight to global memory; only the 3-bit context is read back per block step).
    std::uint8_t contexts[kWarps][2][2048];
    std::uint16_t renorm[kWarps][2][kChunk];
};

__device__ std::uint32_t symbol_of(const std::uint16_t* ends, int n, std::uint32_t slot) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (slot < ends[mid]) { hi = mid; } else { lo = mid + 1; }
    }
    return std::uint32_t(lo);
}

// A warp's view of its segment's renormalization stream, staged a chunk at a time in
// shared memory: refill() loads the next chunk coalesced (carrying the unconsumed tail),
// take() hands the needing lanes their words in ascending lane order through one ballot.
struct Renorm {
    const std::uint16_t* words; // next refill's global source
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
        len  = carry + load;
        pos  = 0;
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

    for (int i = int(threadIdx.x); i < int(sizeof(header) / 4); i += int(blockDim.x)) {
        reinterpret_cast<std::uint32_t*>(&header)[i] =
            reinterpret_cast<const std::uint32_t*>(source)[i];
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

    // Two segments a warp, interleaved step by step: while one chain waits on its
    // shared loads the other issues, so the launch latency at narrow batch sizes is
    // roughly one chain, not two. A lone trailing segment runs the second chain idle.
    if (segment < nseg) {
        const std::uint32_t seg_b = segment + kWarps * blocks_per_job < nseg
                                        ? segment + kWarps * blocks_per_job
                                        : segment;
        const bool dual = seg_b != segment;
        const std::uint8_t* segs[2] = {source + header.offsets[segment],
                                       source + header.offsets[seg_b]};
        Renorm renorms[2] = {
            {reinterpret_cast<const std::uint16_t*>(segs[0] + sizeof(std::uint32_t) * kMxfp4Lanes),
             reinterpret_cast<const std::uint16_t*>(source + header.offsets[segment + 1]),
             tables.renorm[warp][0], 0, 0, lane},
            {reinterpret_cast<const std::uint16_t*>(segs[1] + sizeof(std::uint32_t) * kMxfp4Lanes),
             reinterpret_cast<const std::uint16_t*>(source + header.offsets[seg_b + 1]),
             tables.renorm[warp][1], 0, 0, lane}};
        std::uint32_t xs[2] = {0, 0};
        std::uint8_t* outs[2] = {target + std::size_t(segment) * kMxfp4SegmentBytes,
                                 target + std::size_t(seg_b) * kMxfp4SegmentBytes};
        for (int c = 0; c < 2; ++c) {
            if (c == 1 && !dual) { break; }
            renorms[c].refill();
            const auto* halves = reinterpret_cast<const std::uint16_t*>(segs[c]);
            xs[c] = halves[2 * lane] | (std::uint32_t(halves[2 * lane + 1]) << 16);
        }
        const auto scale_step = [&](int c, std::uint32_t g) {
            std::uint32_t& x = xs[c];
            const std::uint32_t slot = x & 4095;
            const std::uint32_t s    = tables.scale_lut[slot];
            const std::uint32_t lo   = s ? tables.scale_ends[s - 1] : 0;
            x = (x >> 12) * (tables.scale_ends[s] - lo) + slot - lo;
            renorms[c].take(x, error);
            const std::uint32_t at = g * kMxfp4Lanes + lane;
            const int my_ctx = mxfp4_context(int(s));
            const int pair_ctx = __shfl_sync(~0u, my_ctx, lane | 1);
            if ((lane & 1) == 0) {
                tables.contexts[warp][c][at / 2] = std::uint8_t(my_ctx | (pair_ctx << 4));
            }
            outs[c][at * kMxfp4BlockBytes] = std::uint8_t(s);
        };
        for (std::uint32_t g = 0; g < kMxfp4Restart / kMxfp4Lanes; ++g) {
            scale_step(0, g);
            if (dual) { scale_step(1, g); }
        }
        __syncwarp();
        const auto block_step = [&](int c, std::uint32_t b) {
            std::uint32_t& x = xs[c];
            const std::uint8_t packed = tables.contexts[warp][c][b / 2];
            const int ctx = (b & 1) ? (packed >> 4) : (packed & 15);
            const std::uint16_t* ends = tables.code_ends[ctx];
            const std::uint32_t slot = x & 4095;
            const std::uint32_t s    = tables.code_lut[ctx][slot];
            const std::uint32_t lo   = s ? ends[s - 1] : 0;
            x = (x >> 12) * (ends[s] - lo) + slot - lo;
            renorms[c].take(x, error);
            const std::uint32_t high = __shfl_sync(~0u, s, (lane + 16) & 31);
            if (lane < 16) {
                outs[c][b * kMxfp4BlockBytes + 1 + lane] = std::uint8_t(s | (high << 4));
            }
        };
        for (std::uint32_t b = 0; b < kMxfp4Restart; ++b) {
            block_step(0, b);
            if (dual) { block_step(1, b); }
        }
        bool bad = __ballot_sync(~0u, xs[0] != kMxfp4RansLower) != 0 || !renorms[0].drained();
        if (dual) {
            bad = bad || __ballot_sync(~0u, xs[1] != kMxfp4RansLower) != 0 ||
                  !renorms[1].drained();
        }
        if (bad && lane == 0) { atomicExch(error, 1u); }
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
        max_segments == 0 ? 1 : (max_segments + 2 * kWarps - 1) / (2 * kWarps);
    mxfp4_rans_decode<<<count * blocks_per_job, kWarps * 32, 0, stream>>>(
        jobs, blocks_per_job, error);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
