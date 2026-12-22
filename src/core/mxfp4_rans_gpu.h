#pragma once

// GPU NMR1 / NMR2 decoders (core/mxfp4_rans.h): compressed blobs staged in device memory
// are decoded straight into raw MXFP4 slots.
//   NMR1: S <= 24 segments of 4,096 blocks, 8 warps/block, shared 4096-entry LUTs.
//   NMR2: S <= 192 segments of 512 blocks, 4 warps/block, double-buffered SMEM ring stream,
//         zero LUT build, compact 16-entry CDF thresholds cached in registers.

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer {

struct Mxfp4RansJob {
    const void* source = nullptr; // the stored bytes, in device memory
    void* target       = nullptr; // raw_bytes + zero_tail of room
    std::uint32_t stored_bytes = 0;
    std::uint32_t raw_bytes    = 0;
    std::uint32_t zero_tail    = 0; // zeroed after the raw bytes (the kernels' overread guard)
    std::uint32_t reserved     = 0;
};

// NMR1 GPU decode (S <= 24).
void mxfp4_rans_decode_gpu(const Mxfp4RansJob* jobs, std::uint32_t count,
                           std::uint32_t max_segments, std::uint32_t* error,
                           cudaStream_t stream);

// NMR2 GPU decode (S <= 192, double-buffered SMEM segment stream, compact CDFs in regs).
void mxfp4_rans_v2_decode_gpu(const Mxfp4RansJob* jobs, std::uint32_t count,
                              std::uint32_t max_segments, std::uint32_t* error,
                              cudaStream_t stream);

} // namespace ninfer
