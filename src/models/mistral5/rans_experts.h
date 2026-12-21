#pragma once

// --expert-rans at load: the pinned host experts the materializer placed are compacted in
// place into NMR1-compressed form (core/mxfp4_rans.h) inside the same pinned block, the
// freed tails take the next experts of the pinning order straight off the NVMe, and the
// experts that stay on disk point at a compressed sidecar when one is available. Nothing
// under /opt/models is touched, and every byte the runtime later decodes was verified
// against its raw blob while the sidecar was built.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "models/expert_banks.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace ninfer::models::mistral5 {

// Rewrites `banks`' blobs in place. `files` is the delivery's file list (the artifact's
// files in order); a usable sidecar is appended to it. `assumed_cache` is the device cache
// the pinning order assumed (load's estimate), so the fill continues the materializer's
// own sequence. A shape the codec does not code leaves the banks untouched.
void rans_compress_experts(const artifact::Reader& reader,
                           const artifact::MaterializedArtifact& backing,
                           std::vector<ExpertBanks>& banks,
                           std::vector<std::filesystem::path>& files,
                           const std::filesystem::path& routing_profile,
                           const std::filesystem::path& cache_dir,
                           std::optional<std::uint64_t> assumed_cache);

} // namespace ninfer::models::mistral5
