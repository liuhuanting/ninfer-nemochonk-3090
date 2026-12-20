#include "core/mxfp4_rans_gpu.h"

#include "core/device.h"
#include "core/mxfp4_rans.h"

#include <cstdint>
#include <mutex>

namespace ninfer {
namespace {

constexpr int kWarps       = 4;
constexpr int kChunk       = 512; // renormalization words a warp stages in shared memory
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
    std::uint16_t code_lut[5][4096]; // symbol << 12 | (freq - 1)
    std::uint8_t scales[kWarps][4096]; // each warp's segment scales, for its contexts
    std::uint16_t renorm[kWarps][kChunk];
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
    mxfp4_rans_decode_kernel(const Mxfp4RansJob* jobs, std::uint32_t blocks_per_job,
                      std::uint32_t* error) {
    extern __shared__ std::uint8_t shared_raw[];
    auto& tables = *reinterpret_cast<Tables*>(shared_raw);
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
            const std::uint32_t sym = symbol_of(tables.code_ends[c], 16, std::uint32_t(i));
            const std::uint32_t lo = sym ? tables.code_ends[c][sym - 1] : 0;
            tables.code_lut[c][i] =
                std::uint16_t((sym << 12) | (tables.code_ends[c][sym] - lo - 1));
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
        // Segment starts are only 2-byte aligned in the wire format: assemble the lane's
        // state from its two halves instead of loading a word.
        const auto* state_halves = reinterpret_cast<const std::uint16_t*>(seg);
        std::uint32_t x = state_halves[2 * lane] | (std::uint32_t(state_halves[2 * lane + 1]) << 16);
        std::uint8_t* out = target + std::size_t(segment) * kMxfp4SegmentBytes;
        // Scales first: 128 groups of 32 consecutive scales, this warp's lanes in order.
        // They stay in shared memory: every block step below reads one back for its
        // context, and a global read there would put DRAM latency on the serial chain.
        std::uint8_t* my_scales = tables.scales[warp];
        for (std::uint32_t g = 0; g < kMxfp4Restart / kMxfp4Lanes; ++g) {
            const std::uint32_t slot = x & 4095;
            const std::uint32_t s    = tables.scale_lut[slot];
            const std::uint32_t lo   = s ? tables.scale_ends[s - 1] : 0;
            x = (x >> 12) * (tables.scale_ends[s] - lo) + slot - lo;
            renorm.take(x, error);
            my_scales[g * kMxfp4Lanes + lane] = std::uint8_t(s);
            out[(g * kMxfp4Lanes + lane) * kMxfp4BlockBytes] = std::uint8_t(s);
        }
        __syncwarp();
        // Then the blocks: lanes 0..15 the low nibbles in byte order, 16..31 the high
        // nibbles, packed through one shuffle.
        for (std::uint32_t b = 0; b < kMxfp4Restart; ++b) {
            const int ctx = mxfp4_context(my_scales[b]);
            const std::uint32_t slot = x & 4095;
            const std::uint32_t packed = tables.code_lut[ctx][slot];
            const std::uint32_t s    = packed >> 12;
            const std::uint32_t lo   = s ? tables.code_ends[ctx][s - 1] : 0;
            x = (x >> 12) * ((packed & 4095) + 1) + slot - lo;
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

} // namespace

void mxfp4_rans_decode_gpu(const Mxfp4RansJob* jobs, std::uint32_t count,
                           std::uint32_t max_segments, std::uint32_t* error,
                           cudaStream_t stream) {
    if (count == 0) { return; }
    const std::uint32_t blocks_per_job =
        max_segments == 0 ? 1 : (max_segments + kWarps - 1) / kWarps;
    static std::once_flag shared_once;
    std::call_once(shared_once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(mxfp4_rans_decode_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(sizeof(Tables))));
    });
    mxfp4_rans_decode_kernel<<<count * blocks_per_job, kWarps * 32, sizeof(Tables), stream>>>(
        jobs, blocks_per_job, error);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer
