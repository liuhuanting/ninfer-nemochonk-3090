#pragma once

// The GPU NMR1 decoder (core/mxfp4_rans.h): compressed blobs staged in device memory are
// decoded straight into the raw MXFP4 slots the execution kernels read, so only the
// compressed bytes ever cross PCIe. One warp decodes one restart segment (its lane is the
// rANS lane; renormalizations are consumed in ascending lane order through one ballot and
// a prefix popcount, exactly the CPU decoder's order), and a block's warps share the blob's
// CDF tables in shared memory. The launch is an ordinary kernel on the caller's copy
// stream -- fixed descriptor and arena addresses, nothing captured -- so CUDA Graphs that
// wait on the delivery service replay unchanged.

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

// Decodes `count` jobs from the device array `jobs`. `max_segments` bounds every job's
// restart segments (raw_bytes / kMxfp4SegmentBytes of the largest); warps past a job's own
// segments retire at once. A raw-fallback job (stored_bytes == raw_bytes) is copied
// verbatim. `error` (a device word the caller zeroes first) is set when any stream is
// malformed: wrong header, a lane that does not end at the lower bound, or renormalizations
// that do not end exactly at a segment's end.
void mxfp4_rans_decode_gpu(const Mxfp4RansJob* jobs, std::uint32_t count,
                           std::uint32_t max_segments, std::uint32_t* error,
                           cudaStream_t stream);

} // namespace ninfer
