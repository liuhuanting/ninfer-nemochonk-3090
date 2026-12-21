#include "models/mistral5/pal2_experts.h"

#include "core/compressed_arena.h"
#include "core/mxfp4_pal2.h"
#include "models/expert_profile.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

namespace ninfer::models::mistral5 {
namespace {

void pread_all(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
    auto* at = static_cast<std::uint8_t*>(dst);
    while (bytes) {
        const ssize_t got = ::pread(fd, at, bytes, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) { continue; }
        if (got <= 0) { throw std::runtime_error("PAL2: short file read"); }
        at += got;
        offset += std::uint64_t(got);
        bytes -= std::size_t(got);
    }
}

struct Refs {
    std::vector<ExpertBlob*> blobs;
    std::uint32_t raw_bytes = 0;
    std::size_t experts     = 0;
};

[[nodiscard]] std::optional<Refs> collect(std::vector<ExpertBanks>& banks) {
    Refs refs;
    for (auto& bank : banks) {
        refs.experts = bank.delivery.experts.size();
        for (auto& expert : bank.delivery.experts) {
            if (expert.size() != 2) { return std::nullopt; }
            for (auto& blob : expert) {
                if (refs.raw_bytes == 0) { refs.raw_bytes = std::uint32_t(blob.bytes); }
                if (blob.bytes != refs.raw_bytes || !mxfp4_pal2_codable(blob.bytes)) {
                    return std::nullopt;
                }
                refs.blobs.push_back(&blob);
            }
        }
    }
    if (refs.blobs.empty()) { return std::nullopt; }
    return refs;
}

void read_raw(const ExpertBlob& blob, const std::vector<int>& fds, std::uint8_t* dst) {
    if (blob.pinned) {
        std::memcpy(dst, blob.pinned, blob.bytes);
        return;
    }
    std::uint64_t at = 0;
    for (const auto& extent : blob.extents) {
        pread_all(fds[extent.file], dst + at, std::size_t(extent.bytes), extent.offset);
        at += extent.bytes;
    }
}

} // namespace

void pal2_compact_experts(const artifact::Reader& reader,
                          const artifact::MaterializedArtifact& backing,
                          std::vector<ExpertBanks>& banks,
                          const std::vector<std::filesystem::path>& files,
                          const std::filesystem::path& routing_profile,
                          std::optional<std::uint64_t> assumed_cache,
                          bool use_pal1,
                          FxsHostPool* fxs_pool) {
    const char* label = use_pal1 ? "PAL1-2level" : "PAL2-bitmap";
    const auto refs = collect(banks);
    if (!refs) {
        std::fprintf(stderr, "Mistral 5: %s skipped (expert shape is not codable)\n", label);
        return;
    }
    const std::uint32_t raw_bytes = refs->raw_bytes;
    if ((raw_bytes % kMxfp4Pal2ArenaAlign) != 0) {
        std::fprintf(stderr, "Mistral 5: %s skipped (raw blob not 256 B aligned)\n", label);
        return;
    }
    const auto encode_blob = [&](const std::uint8_t* src, std::uint8_t* dst,
                                 bool& keep_raw, std::size_t& raw_fb,
                                 std::size_t& inv_fb) -> std::uint32_t {
        const std::uint32_t encoded =
            use_pal1 ? mxfp4_pal1_encode(src, raw_bytes, dst)
                     : mxfp4_pal2_encode(src, raw_bytes, dst);
        keep_raw = false;
        if (encoded == 0) {
            ++inv_fb;
            keep_raw = true;
            return 0;
        }
        if (use_pal1) {
            const auto hdr = mxfp4_pal1_header_fast(dst, encoded, raw_bytes);
            if (!hdr || (hdr->flags & kMxfp4Pal1FlagRaw) != 0 || encoded >= raw_bytes) {
                ++raw_fb;
                keep_raw = true;
                return 0;
            }
        } else {
            const auto hdr = mxfp4_pal2_header_fast(dst, encoded, raw_bytes);
            if (!hdr || (hdr->flags & kMxfp4Pal2FlagRaw) != 0 || encoded >= raw_bytes) {
                ++raw_fb;
                keep_raw = true;
                return 0;
            }
        }
        return encoded;
    };

    if (fxs_pool != nullptr) {
        // FXS fixed-size two-class host swap slot pool carved in-place from the pinned regions.
        // Every slot packs blob 0 at +0 and blob 1 at +align256(len0), matching FXS VRAM slots
        // so full-duplex H2D and D2H swaps transfer one contiguous range per expert.
        const std::uint32_t large_bytes  = std::uint32_t(CompressedArena::round(raw_bytes) * 2ULL);
        const std::uint32_t normal_bytes = std::min<std::uint32_t>(
            large_bytes,
            use_pal1 ? 3223552u : 3252224u); // 3.074 MiB (>p99 PAL1) / 3.102 MiB (PAL2)
        fxs_pool->normal_bytes = normal_bytes;
        fxs_pool->large_bytes  = large_bytes;
        fxs_pool->slots.clear();
        fxs_pool->free_slots[0].clear();
        fxs_pool->free_slots[1].clear();

        struct PinnedExpert {
            std::uint32_t layer;
            std::uint32_t expert;
            std::byte* first_addr;
            std::byte* second_addr;
        };
        struct Region {
            std::uintptr_t key;
            std::vector<ExpertBlob*> blobs;
            std::vector<PinnedExpert> experts;
            std::byte* first = nullptr;
            std::byte* end   = nullptr;
        };
        std::map<std::uintptr_t, Region> regions;
        struct SplitSaved {
            std::uint32_t layer;
            std::uint32_t expert;
            std::vector<std::uint8_t> raw[2];
        };
        std::vector<SplitSaved> split_saved;

        for (std::uint32_t l = 0; l < banks.size(); ++l) {
            auto& exps = banks[l].delivery.experts;
            for (std::uint32_t e = 0; e < exps.size(); ++e) {
                auto& b0 = exps[e][0];
                auto& b1 = exps[e][1];
                if (!b0.pinned && !b1.pinned) { continue; }
                if (b0.pinned && b1.pinned && b0.pinned_region == b1.pinned_region &&
                    b0.stored_bytes == 0 && b1.stored_bytes == 0) {
                    auto& reg = regions[b0.pinned_region];
                    reg.key   = b0.pinned_region;
                    reg.blobs.push_back(&b0);
                    reg.blobs.push_back(&b1);
                    auto* p0 = const_cast<std::byte*>(static_cast<const std::byte*>(b0.pinned));
                    auto* p1 = const_cast<std::byte*>(static_cast<const std::byte*>(b1.pinned));
                    reg.experts.push_back({l, e, std::min(p0, p1), std::max(p0, p1)});
                } else {
                    // Rare expert straddling a pinned region boundary (or half-pinned):
                    // save raw bytes before compaction and re-place in Phase 2.
                    if (b0.pinned) {
                        auto& reg = regions[b0.pinned_region];
                        reg.key   = b0.pinned_region;
                        reg.blobs.push_back(&b0);
                    }
                    if (b1.pinned) {
                        auto& reg = regions[b1.pinned_region];
                        reg.key   = b1.pinned_region;
                        reg.blobs.push_back(&b1);
                    }
                    SplitSaved sv{l, e, {{}, {}}};
                    if (b0.pinned && b1.pinned) {
                        sv.raw[0].resize(raw_bytes);
                        sv.raw[1].resize(raw_bytes);
                        std::memcpy(sv.raw[0].data(), b0.pinned, raw_bytes);
                        std::memcpy(sv.raw[1].data(), b1.pinned, raw_bytes);
                        split_saved.push_back(std::move(sv));
                    }
                    for (auto* bp : {&b0, &b1}) {
                        if (bp->pinned) {
                            bp->extents       = bp->origin;
                            bp->pinned        = nullptr;
                            bp->pinned_device = nullptr;
                            bp->pinned_region = 0;
                            bp->pal2_bytes    = 0;
                        }
                    }
                }
            }
        }
        if (regions.empty()) { return; }
        for (auto& [key, reg] : regions) {
            std::sort(reg.blobs.begin(), reg.blobs.end(),
                      [](const ExpertBlob* a, const ExpertBlob* b) { return a->pinned < b->pinned; });
            reg.first = const_cast<std::byte*>(static_cast<const std::byte*>(reg.blobs.front()->pinned));
            reg.end   = reg.first;
            for (const ExpertBlob* blob : reg.blobs) {
                auto* at = const_cast<std::byte*>(static_cast<const std::byte*>(blob->pinned));
                if (at < reg.end || at - reg.end > (1 << 20)) {
                    throw std::runtime_error("FXS: pinned host layout is not contiguous");
                }
                reg.end = at + blob->bytes;
            }
            std::sort(reg.experts.begin(), reg.experts.end(),
                      [](const PinnedExpert& a, const PinnedExpert& b) {
                          return a.first_addr < b.first_addr;
                      });
        }

        std::vector<std::uint8_t> wire0(std::max(mxfp4_pal2_max_bytes(raw_bytes),
                                                 mxfp4_pal1_max_bytes(raw_bytes)));
        std::vector<std::uint8_t> wire1(wire0.size());
        std::vector<std::uint8_t> raw_tmp[2] = {std::vector<std::uint8_t>(raw_bytes),
                                                std::vector<std::uint8_t>(raw_bytes)};
        std::uint64_t stored_total = 0, raw_total = 0;
        std::size_t raw_fallback = 0, invalid_fallback = 0, filled_experts = 0;

        struct Tail {
            std::byte* at;
            std::uint64_t left;
            std::uintptr_t region;
        };
        std::vector<Tail> tails;

        // Phase 1: compact already-pinned pairs in-place into fixed-size FxsHostSlots.
        for (auto& [key, reg] : regions) {
            std::byte* cursor = reg.first;
            for (const auto& pe : reg.experts) {
                auto& blobs = banks[pe.layer].delivery.experts[pe.expert];
                const auto* src0 = static_cast<const std::uint8_t*>(blobs[0].pinned);
                const auto* src1 = static_cast<const std::uint8_t*>(blobs[1].pinned);
                bool raw0 = false, raw1 = false;
                const std::uint32_t enc0 =
                    encode_blob(src0, wire0.data(), raw0, raw_fallback, invalid_fallback);
                const std::uint32_t enc1 =
                    encode_blob(src1, wire1.data(), raw1, raw_fallback, invalid_fallback);
                const std::uint32_t len0 = raw0 ? raw_bytes : enc0;
                const std::uint32_t len1 = raw1 ? raw_bytes : enc1;
                const std::uint32_t off1 = std::uint32_t(CompressedArena::round(len0));
                const std::uint32_t need = off1 + len1;
                const std::uint8_t cls   = (need <= normal_bytes) ? 0u : 1u;
                const std::uint32_t cap  = (cls == 0u) ? normal_bytes : large_bytes;
                if (raw0) { std::memcpy(raw_tmp[0].data(), src0, raw_bytes); }
                if (raw1) { std::memcpy(raw_tmp[1].data(), src1, raw_bytes); }
                if (cursor + cap > reg.end) {
                    throw std::runtime_error("FXS: in-place slot compaction overflowed region");
                }
                std::memcpy(cursor, raw0 ? raw_tmp[0].data() : wire0.data(), len0);
                std::memcpy(cursor + off1, raw1 ? raw_tmp[1].data() : wire1.data(), len1);
                blobs[0].pinned        = cursor;
                blobs[0].pinned_device = backing.pinned_device_alias(cursor, len0);
                blobs[0].pinned_region = key;
                blobs[0].pal2_bytes    = raw0 ? 0 : len0;
                blobs[1].pinned        = cursor + off1;
                blobs[1].pinned_device = backing.pinned_device_alias(cursor + off1, len1);
                blobs[1].pinned_region = key;
                blobs[1].pal2_bytes    = raw1 ? 0 : len1;
                fxs_pool->slots.push_back(FxsHostSlot{
                    cursor, backing.pinned_device_alias(cursor, cap), key, cap, cls,
                    std::int32_t(pe.layer), std::int32_t(pe.expert)});
                raw_total += 2ULL * raw_bytes;
                stored_total += std::uint64_t(len0) + len1;
                cursor += cap;
            }
            if (reg.end > cursor) {
                tails.push_back({cursor, std::uint64_t(reg.end - cursor), key});
            }
        }

        // Helper to carve one slot of size `cap` from the freed tails.
        const auto alloc_tail = [&](std::uint32_t cap) -> std::pair<std::byte*, std::uintptr_t> {
            for (auto& t : tails) {
                if (t.left >= cap) {
                    std::byte* at = t.at;
                    t.at += cap;
                    t.left -= cap;
                    return {at, t.region};
                }
            }
            return {nullptr, 0};
        };

        // Reserve free swap slots first so full-duplex H2D+D2H swaps always have disjoint targets
        // (16 Normal + 32 Large cover concurrent misses and large-expert rotation).
        constexpr std::size_t kReserveLarge  = 32;
        constexpr std::size_t kReserveNormal = 16;
        for (std::size_t i = 0; i < kReserveLarge; ++i) {
            const auto [at, rk] = alloc_tail(large_bytes);
            if (!at) { break; }
            const auto idx = std::int32_t(fxs_pool->slots.size());
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, large_bytes), rk, large_bytes, 1u, -1, -1});
            fxs_pool->free_slots[1].push_back(idx);
        }
        for (std::size_t i = 0; i < kReserveNormal; ++i) {
            const auto [at, rk] = alloc_tail(normal_bytes);
            if (!at) { break; }
            const auto idx = std::int32_t(fxs_pool->slots.size());
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, normal_bytes), rk, normal_bytes, 0u, -1, -1});
            fxs_pool->free_slots[0].push_back(idx);
        }

        // Phase 2: refill remaining tail space with split experts + next experts in pinning order.
        std::vector<int> fds;
        for (const auto& file : files) { fds.push_back(::open(file.c_str(), O_RDONLY | O_CLOEXEC)); }
        const auto close_fds = [&] {
            for (int fd : fds) {
                if (fd >= 0) { ::close(fd); }
            }
        };

        const auto place_expert = [&](std::uint32_t l, std::uint32_t e,
                                      const std::uint8_t* r0, const std::uint8_t* r1) -> bool {
            bool raw0 = false, raw1 = false;
            const std::uint32_t enc0 =
                encode_blob(r0, wire0.data(), raw0, raw_fallback, invalid_fallback);
            const std::uint32_t enc1 =
                encode_blob(r1, wire1.data(), raw1, raw_fallback, invalid_fallback);
            const std::uint32_t len0 = raw0 ? raw_bytes : enc0;
            const std::uint32_t len1 = raw1 ? raw_bytes : enc1;
            const std::uint32_t off1 = std::uint32_t(CompressedArena::round(len0));
            const std::uint32_t need = off1 + len1;
            const std::uint8_t cls   = (need <= normal_bytes) ? 0u : 1u;
            const std::uint32_t cap  = (cls == 0u) ? normal_bytes : large_bytes;
            const auto [at, rk]      = alloc_tail(cap);
            if (!at) { return false; }
            std::memcpy(at, raw0 ? r0 : wire0.data(), len0);
            std::memcpy(at + off1, raw1 ? r1 : wire1.data(), len1);
            auto& blobs            = banks[l].delivery.experts[e];
            blobs[0].origin        = blobs[0].extents.empty() ? blobs[0].origin : blobs[0].extents;
            blobs[0].origin_stored = 0;
            blobs[0].extents.clear();
            blobs[0].pinned        = at;
            blobs[0].pinned_device = backing.pinned_device_alias(at, len0);
            blobs[0].pinned_region = rk;
            blobs[0].pal2_bytes    = raw0 ? 0 : len0;
            blobs[1].origin        = blobs[1].extents.empty() ? blobs[1].origin : blobs[1].extents;
            blobs[1].origin_stored = 0;
            blobs[1].extents.clear();
            blobs[1].pinned        = at + off1;
            blobs[1].pinned_device = backing.pinned_device_alias(at + off1, len1);
            blobs[1].pinned_region = rk;
            blobs[1].pal2_bytes    = raw1 ? 0 : len1;
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, cap), rk, cap, cls,
                std::int32_t(l), std::int32_t(e)});
            raw_total += 2ULL * raw_bytes;
            stored_total += std::uint64_t(len0) + len1;
            return true;
        };

        for (const auto& sv : split_saved) {
            if (place_expert(sv.layer, sv.expert, sv.raw[0].data(), sv.raw[1].data())) {
                ++filled_experts;
            }
        }

        std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
        {
            std::vector<std::size_t> widths(banks.size(), refs->experts);
            if (const auto profile = expert_profile(routing_profile, reader.artifact_id(),
                                                    "mistral5", widths,
                                                    reader.directory().expert_counts)) {
                order = pinning_order(*profile, 0);
                std::sort(order.begin(), order.end(), [&](auto a, auto b) {
                    const auto x = (*profile)[a.first][a.second],
                               y = (*profile)[b.first][b.second];
                    return x == y ? a < b : x > y;
                });
                const std::size_t skip =
                    assumed_cache ? std::size_t(*assumed_cache / (2ULL * raw_bytes)) : 0;
                const auto mid = order.begin() + std::ptrdiff_t(std::min(skip, order.size()));
                std::reverse(order.begin(), mid);
                std::rotate(order.begin(), mid, order.end());
            } else {
                for (std::uint32_t bank = 0; bank < banks.size(); ++bank) {
                    for (std::uint32_t e = 0; e < refs->experts; ++e) {
                        order.emplace_back(bank, e);
                    }
                }
            }
        }

        for (const auto& [bank, expert] : order) {
            auto& blobs = banks[bank].delivery.experts[expert];
            if (blobs[0].pinned || blobs[1].pinned) { continue; }
            if (blobs[0].stored_bytes != 0 || blobs[1].stored_bytes != 0) { continue; }
            bool any_room = false;
            for (const auto& t : tails) {
                if (t.left >= normal_bytes) { any_room = true; break; }
            }
            if (!any_room) { break; }
            read_raw(blobs[0], fds, raw_tmp[0].data());
            read_raw(blobs[1], fds, raw_tmp[1].data());
            if (place_expert(bank, expert, raw_tmp[0].data(), raw_tmp[1].data())) {
                ++filled_experts;
            }
        }
        close_fds();

        // Any leftover tail space >= normal_bytes becomes extra free swap slots.
        for (;;) {
            const auto [at, rk] = alloc_tail(normal_bytes);
            if (!at) { break; }
            const auto idx = std::int32_t(fxs_pool->slots.size());
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, normal_bytes), rk, normal_bytes, 0u, -1, -1});
            fxs_pool->free_slots[0].push_back(idx);
        }

        std::size_t complete = 0, unpinned = 0, total_experts = 0;
        for (const auto& bank : banks) {
            for (const auto& expert : bank.delivery.experts) {
                ++total_experts;
                const bool pinned = std::all_of(expert.begin(), expert.end(),
                                                [](const auto& b) { return b.pinned != nullptr; });
                complete += pinned;
                unpinned += !pinned;
            }
        }
        const double ratio = raw_total ? double(stored_total) / double(raw_total) : 1.0;
        std::fprintf(stderr,
                     "Mistral 5: FXS %s host pool %zu/%zu pinned (+%zu filled), "
                     "%zu swap slots (%zu free normal + %zu free large), "
                     "%.1f/%.1f MiB (R=%.6f), raw-scale fallback %zu (invalid %zu), "
                     "%zu left for exclusive VRAM prime\n",
                     label, complete, total_experts, filled_experts, fxs_pool->slots.size(),
                     fxs_pool->free_slots[0].size(), fxs_pool->free_slots[1].size(),
                     double(stored_total) / 1048576.0, double(raw_total) / 1048576.0, ratio,
                     raw_fallback, invalid_fallback, unpinned);
        return;
    }

    struct Region {
        std::uintptr_t key;
        std::vector<ExpertBlob*> pinned;
        std::byte* first;
        std::byte* end;
    };
    std::map<std::uintptr_t, Region> regions;
    for (ExpertBlob* blob : refs->blobs) {
        if (!blob->pinned || blob->stored_bytes != 0 || blob->pal2_bytes != 0) { continue; }
        auto& region = regions[blob->pinned_region];
        region.key   = blob->pinned_region;
        region.pinned.push_back(blob);
    }
    if (regions.empty()) { return; }
    for (auto& [key, region] : regions) {
        std::sort(region.pinned.begin(), region.pinned.end(),
                  [](const ExpertBlob* a, const ExpertBlob* b) { return a->pinned < b->pinned; });
        region.first = const_cast<std::byte*>(
            static_cast<const std::byte*>(region.pinned.front()->pinned));
        region.end = region.first;
        for (const ExpertBlob* blob : region.pinned) {
            auto* at = const_cast<std::byte*>(static_cast<const std::byte*>(blob->pinned));
            if (at < region.end || at - region.end > (1 << 20)) {
                std::fprintf(stderr, "Mistral 5: PAL2-bitmap skipped (pinned layout is not one "
                                     "expert sequence)\n");
                return;
            }
            region.end = at + blob->bytes;
        }
    }

    std::vector<std::uint8_t> wire(std::max(mxfp4_pal2_max_bytes(raw_bytes),
                                            mxfp4_pal1_max_bytes(raw_bytes))),
        raw_tmp(raw_bytes);
    std::vector<Mxfp4Pal2DirEntry> directory;
    directory.reserve(refs->blobs.size());
    std::uint64_t stored_total = 0, raw_total = 0;
    std::size_t compacted_blobs = 0, raw_fallback = 0, invalid_fallback = 0;

    struct Tail {
        std::byte* at;
        std::uint64_t left;
        std::uintptr_t region;
    };
    std::vector<Tail> tails;

    // Phase 1: compact already-pinned host blobs in-place inside each registered block.
    for (auto& [key, region] : regions) {
        std::byte* cursor = region.first;
        for (ExpertBlob* blob : region.pinned) {
            const auto* src = static_cast<const std::uint8_t*>(blob->pinned);
            raw_total += raw_bytes;
            bool keep_raw = false;
            const std::uint32_t encoded =
                encode_blob(src, wire.data(), keep_raw, raw_fallback, invalid_fallback);
            if (keep_raw) {
                if (cursor != reinterpret_cast<std::byte*>(const_cast<std::uint8_t*>(src))) {
                    std::memmove(cursor, src, raw_bytes);
                }
                blob->pinned        = cursor;
                blob->pinned_device = backing.pinned_device_alias(cursor, raw_bytes);
                blob->pal2_bytes    = 0;
                directory.push_back({std::uint64_t(cursor - region.first), raw_bytes, 1u});
                stored_total += raw_bytes;
                cursor += raw_bytes;
            } else {
                std::memcpy(cursor, wire.data(), encoded);
                blob->pinned        = cursor;
                blob->pinned_device = backing.pinned_device_alias(cursor, encoded);
                blob->pal2_bytes    = encoded;
                directory.push_back({std::uint64_t(cursor - region.first), encoded, 0u});
                stored_total += encoded;
                ++compacted_blobs;
                cursor += CompressedArena::round(encoded);
            }
        }
        if (region.end > cursor) {
            tails.push_back({cursor, std::uint64_t(region.end - cursor), key});
        }
    }

    // Phase 2: refill the freed tails with the next complete experts in the pinning order.
    std::vector<int> fds;
    for (const auto& file : files) { fds.push_back(::open(file.c_str(), O_RDONLY | O_CLOEXEC)); }
    const auto close_fds = [&] {
        for (int fd : fds) {
            if (fd >= 0) { ::close(fd); }
        }
    };

    std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
    {
        std::vector<std::size_t> widths(banks.size(), refs->experts);
        if (const auto profile = expert_profile(routing_profile, reader.artifact_id(),
                                                "mistral5", widths,
                                                reader.directory().expert_counts)) {
            order = pinning_order(*profile, 0);
            std::sort(order.begin(), order.end(), [&](auto a, auto b) {
                const auto x = (*profile)[a.first][a.second], y = (*profile)[b.first][b.second];
                return x == y ? a < b : x > y;
            });
            const std::size_t skip =
                assumed_cache ? std::size_t(*assumed_cache / (2ULL * raw_bytes)) : 0;
            const auto mid = order.begin() + std::ptrdiff_t(std::min(skip, order.size()));
            std::reverse(order.begin(), mid);
            std::rotate(order.begin(), mid, order.end());
        } else {
            for (std::uint32_t bank = 0; bank < banks.size(); ++bank) {
                for (std::uint32_t e = 0; e < refs->experts; ++e) { order.emplace_back(bank, e); }
            }
        }
    }

    std::size_t filled_experts = 0;
    std::vector<std::uint8_t> pair_wire[2];
    for (const auto& [bank, expert] : order) {
        if (tails.empty()) { break; }
        auto& blobs = banks[bank].delivery.experts[expert];
        if (blobs[0].pinned || blobs[1].pinned) { continue; }
        std::uint32_t need[2]{};
        bool pair_ok = true;
        bool raw_use[2]{};
        for (std::size_t b = 0; b < 2; ++b) {
            if (blobs[b].stored_bytes != 0) { pair_ok = false; break; }
            read_raw(blobs[b], fds, raw_tmp.data());
            bool keep_raw = false;
            const std::uint32_t encoded =
                encode_blob(raw_tmp.data(), wire.data(), keep_raw, raw_fallback, invalid_fallback);
            if (keep_raw) {
                raw_use[b] = true;
                need[b]    = raw_bytes;
                pair_wire[b].assign(raw_tmp.begin(), raw_tmp.end());
            } else {
                need[b] = encoded;
                pair_wire[b].assign(wire.begin(), wire.begin() + encoded);
            }
        }
        if (!pair_ok) { continue; }
        const std::uint64_t total_need =
            CompressedArena::round(need[0]) + CompressedArena::round(need[1]);
        Tail* tail = nullptr;
        for (auto& candidate : tails) {
            if (candidate.left >= total_need) {
                tail = &candidate;
                break;
            }
        }
        if (!tail) {
            // Check whether the two blobs fit across separate tails.
            Tail* t0 = nullptr;
            Tail* t1 = nullptr;
            for (auto& candidate : tails) {
                if (!t0 && candidate.left >= CompressedArena::round(need[0])) {
                    t0 = &candidate;
                    if (t0->left - CompressedArena::round(need[0]) >= CompressedArena::round(need[1])) {
                        t1 = t0;
                    }
                } else if (!t1 && candidate.left >= CompressedArena::round(need[1])) {
                    t1 = &candidate;
                }
            }
            if (!t0 || !t1) { continue; }
            Tail* chosen[2] = {t0, t1};
            for (std::size_t b = 0; b < 2; ++b) {
                ExpertBlob& blob = blobs[b];
                const std::uint64_t rounded = CompressedArena::round(need[b]);
                std::memcpy(chosen[b]->at, pair_wire[b].data(), need[b]);
                blob.origin        = blob.extents;
                blob.origin_stored = 0;
                blob.extents.clear();
                blob.pinned        = chosen[b]->at;
                blob.pinned_device = backing.pinned_device_alias(chosen[b]->at, need[b]);
                blob.pinned_region =
                    reinterpret_cast<std::uintptr_t>(backing.pinned_registration(chosen[b]->at));
                blob.pal2_bytes    = raw_use[b] ? 0 : need[b];
                raw_total += raw_bytes;
                stored_total += need[b];
                compacted_blobs += raw_use[b] ? 0 : 1;
                chosen[b]->at += rounded;
                chosen[b]->left -= rounded;
            }
            ++filled_experts;
            continue;
        }
        for (std::size_t b = 0; b < 2; ++b) {
            ExpertBlob& blob = blobs[b];
            const std::uint64_t rounded = CompressedArena::round(need[b]);
            std::memcpy(tail->at, pair_wire[b].data(), need[b]);
            blob.origin        = blob.extents;
            blob.origin_stored = 0;
            blob.extents.clear();
            blob.pinned        = tail->at;
            blob.pinned_device = backing.pinned_device_alias(tail->at, need[b]);
            blob.pinned_region =
                reinterpret_cast<std::uintptr_t>(backing.pinned_registration(tail->at));
            blob.pal2_bytes    = raw_use[b] ? 0 : need[b];
            raw_total += raw_bytes;
            stored_total += need[b];
            compacted_blobs += raw_use[b] ? 0 : 1;
            tail->at += rounded;
            tail->left -= rounded;
        }
        ++filled_experts;
    }
    close_fds();

    std::size_t complete = 0, ssd_only = 0, total_experts = 0;
    for (const auto& bank : banks) {
        for (const auto& expert : bank.delivery.experts) {
            ++total_experts;
            const bool pinned = std::all_of(expert.begin(), expert.end(), [](const auto& b) {
                return b.pinned != nullptr;
            });
            complete += pinned;
            ssd_only += !pinned;
        }
    }
    const double ratio = raw_total ? double(stored_total) / double(raw_total) : 1.0;
    for (const auto& entry : directory) {
        if ((entry.offset % kMxfp4Pal2ArenaAlign) != 0) {
            throw std::runtime_error("PAL2: unaligned arena directory entry");
        }
    }
    std::fprintf(stderr,
                 "Mistral 5: %s host arena %zu/%zu complete pinned experts (+%zu filled), "
                 "%.1f/%.1f MiB (R=%.6f), raw-scale fallback %zu (invalid %zu), "
                 "%zu experts still SSD-only (512 MiB headroom held)\n",
                 label, complete, total_experts, filled_experts,
                 double(stored_total) / 1048576.0, double(raw_total) / 1048576.0, ratio,
                 raw_fallback, invalid_fallback, ssd_only);
}

} // namespace ninfer::models::mistral5
