#pragma once

// --expert-pal2 at load: compacts pinned host MXFP4 expert blobs in-place into PAL2-bitmap
// format (core/mxfp4_pal2.h, 256-byte arena aligned, 16-byte directory), verifies memcmp == 0
// round-trip per blob, and refills the freed tails with the next experts in the pinning order.
// E2M1 nibbles remain raw (+0.0 / -0.0 verbatim) for zero-staging inline CPU/GPU decode.

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "models/expert_banks.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

namespace ninfer::models::mistral5 {

void pal2_compact_experts(const artifact::Reader& reader,
                          const artifact::MaterializedArtifact& backing,
                          std::vector<ExpertBanks>& banks,
                          const std::vector<std::filesystem::path>& files,
                          const std::filesystem::path& routing_profile,
                          std::optional<std::uint64_t> assumed_cache,
                          bool use_pal1 = false,
                          FxsHostPool* fxs_pool = nullptr);

} // namespace ninfer::models::mistral5
