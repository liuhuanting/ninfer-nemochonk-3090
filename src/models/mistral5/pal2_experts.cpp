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
        // FXS fixed-size two-class per-blob host swap slot pool carved 100% in-place from the
        // existing pinned host regions (zero extra heap RAM). Every blob slot has capacity <=
        // raw_bytes, so linear in-place compaction inside each region never overlaps unread data.
        const std::uint32_t large_bytes  = std::uint32_t(CompressedArena::round(raw_bytes));
        const std::uint32_t normal_bytes = std::min<std::uint32_t>(
            large_bytes,
            use_pal1 ? 1611776u : 1626112u); // 1.537 MiB (100% w2 + >93% w1) / 1.551 MiB (PAL2)
        fxs_pool->normal_bytes = normal_bytes;
        fxs_pool->large_bytes  = large_bytes;
        fxs_pool->slots.clear();
        fxs_pool->free_slots[0].clear();
        fxs_pool->free_slots[1].clear();

        struct PinnedBlob {
            std::uint32_t layer;
            std::uint32_t expert;
            std::uint8_t blob_idx;
            ExpertBlob* blob;
        };
        struct Region {
            std::uintptr_t key;
            std::vector<PinnedBlob> items;
            std::byte* first = nullptr;
            std::byte* end   = nullptr;
        };
        std::map<std::uintptr_t, Region> regions;
        for (std::uint32_t l = 0; l < banks.size(); ++l) {
            auto& exps = banks[l].delivery.experts;
            for (std::uint32_t e = 0; e < exps.size(); ++e) {
                for (std::uint8_t b = 0; b < exps[e].size(); ++b) {
                    auto& blob = exps[e][b];
                    if (!blob.pinned || blob.stored_bytes != 0 || blob.pal2_bytes != 0) {
                        continue;
                    }
                    auto& reg = regions[blob.pinned_region];
                    reg.key   = blob.pinned_region;
                    reg.items.push_back({l, e, b, &blob});
                }
            }
        }
        if (regions.empty()) { return; }
        for (auto& [key, reg] : regions) {
            std::sort(reg.items.begin(), reg.items.end(),
                      [](const PinnedBlob& a, const PinnedBlob& b) {
                          return a.blob->pinned < b.blob->pinned;
                      });
            reg.first = const_cast<std::byte*>(
                static_cast<const std::byte*>(reg.items.front().blob->pinned));
            reg.end = reg.first;
            for (const auto& item : reg.items) {
                auto* at = const_cast<std::byte*>(static_cast<const std::byte*>(item.blob->pinned));
                if (at < reg.end || at - reg.end > (1 << 20)) {
                    throw std::runtime_error("FXS: pinned host layout is not contiguous");
                }
                reg.end = at + item.blob->bytes;
            }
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

        // Phase 1: compact every already-pinned blob strictly in-place into fixed-size FxsHostSlots.
        for (auto& [key, reg] : regions) {
            std::byte* cursor = reg.first;
            for (const auto& item : reg.items) {
                ExpertBlob* blob = item.blob;
                const auto* src  = static_cast<const std::uint8_t*>(blob->pinned);
                bool keep_raw    = false;
                const std::uint32_t enc =
                    encode_blob(src, wire0.data(), keep_raw, raw_fallback, invalid_fallback);
                const std::uint32_t len = keep_raw ? raw_bytes : enc;
                const std::uint8_t cls  = (len <= normal_bytes) ? 0u : 1u;
                const std::uint32_t cap = (cls == 0u) ? normal_bytes : large_bytes;
                if (cursor + cap > reg.end) {
                    throw std::runtime_error("FXS: in-place blob slot compaction overflowed region");
                }
                if (keep_raw) {
                    if (cursor != reinterpret_cast<std::byte*>(const_cast<std::uint8_t*>(src))) {
                        std::memmove(cursor, src, raw_bytes);
                    }
                } else {
                    std::memcpy(cursor, wire0.data(), len);
                }
                blob->pinned        = cursor;
                blob->pinned_device = backing.pinned_device_alias(cursor, len);
                blob->pinned_region = key;
                blob->pal2_bytes    = keep_raw ? 0 : len;
                fxs_pool->slots.push_back(FxsHostSlot{
                    cursor, backing.pinned_device_alias(cursor, cap), key, cap, cls,
                    std::int32_t(item.layer), std::int32_t(item.expert),
                    std::int8_t(item.blob_idx)});
                raw_total += raw_bytes;
                stored_total += len;
                cursor += cap;
            }
            if (reg.end > cursor) {
                tails.push_back({cursor, std::uint64_t(reg.end - cursor), key});
            }
        }

        // Release any half-pinned boundary expert (only 1 of 2 blobs pinned) into free_slots so
        // every expert starts either completely in Host RAM or completely unpinned for VRAM.
        for (std::size_t idx = 0; idx < fxs_pool->slots.size(); ++idx) {
            auto& hs = fxs_pool->slots[idx];
            if (hs.layer < 0 || hs.expert < 0) { continue; }
            auto& blobs = banks[std::size_t(hs.layer)].delivery.experts[std::size_t(hs.expert)];
            if (blobs[0].pinned && blobs[1].pinned) { continue; }
            auto& b = blobs[std::size_t(hs.blob)];
            b.extents       = b.origin;
            b.pinned        = nullptr;
            b.pinned_device = nullptr;
            b.pinned_region = 0;
            b.pal2_bytes    = 0;
            hs.layer = hs.expert = -1;
            hs.blob = -1;
            fxs_pool->free_slots[hs.size_class].push_back(std::int32_t(idx));
        }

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

        // Reserve free blob swap slots so full-duplex H2D+D2H swaps always have disjoint targets
        // (32 Normal + 64 Large blob slots cover concurrent misses and large-w1 rotation).
        constexpr std::size_t kReserveLarge  = 64;
        constexpr std::size_t kReserveNormal = 32;
        for (std::size_t i = 0; i < kReserveLarge; ++i) {
            const auto [at, rk] = alloc_tail(large_bytes);
            if (!at) { break; }
            const auto idx = std::int32_t(fxs_pool->slots.size());
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, large_bytes), rk, large_bytes, 1u, -1, -1, -1});
            fxs_pool->free_slots[1].push_back(idx);
        }
        for (std::size_t i = 0; i < kReserveNormal; ++i) {
            const auto [at, rk] = alloc_tail(normal_bytes);
            if (!at) { break; }
            const auto idx = std::int32_t(fxs_pool->slots.size());
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, normal_bytes), rk, normal_bytes, 0u, -1, -1, -1});
            fxs_pool->free_slots[0].push_back(idx);
        }

        // Phase 2: refill remaining tail space with complete expert pairs in pinning order.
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
            // Quick check that at least 2 normal blob slots fit across tails before reading disk.
            std::size_t possible = 0;
            for (const auto& t : tails) { possible += std::size_t(t.left / normal_bytes); }
            if (possible < 2) { break; }
            read_raw(blobs[0], fds, raw_tmp[0].data());
            read_raw(blobs[1], fds, raw_tmp[1].data());
            bool raw_use[2]{};
            std::uint32_t len[2]{}, cap[2]{};
            std::uint8_t cls[2]{};
            const std::uint8_t* src_ptr[2]{};
            for (std::size_t b = 0; b < 2; ++b) {
                auto& wire = (b == 0) ? wire0 : wire1;
                const std::uint32_t enc =
                    encode_blob(raw_tmp[b].data(), wire.data(), raw_use[b], raw_fallback,
                                invalid_fallback);
                len[b]     = raw_use[b] ? raw_bytes : enc;
                cls[b]     = (len[b] <= normal_bytes) ? 0u : 1u;
                cap[b]     = (cls[b] == 0u) ? normal_bytes : large_bytes;
                src_ptr[b] = raw_use[b] ? raw_tmp[b].data() : wire.data();
            }
            // Find tails for both blobs before committing either allocation.
            Tail* chosen[2]{nullptr, nullptr};
            for (auto& t : tails) {
                if (!chosen[0] && t.left >= cap[0]) {
                    chosen[0] = &t;
                    if (t.left - cap[0] >= cap[1]) {
                        chosen[1] = &t;
                        break;
                    }
                } else if (!chosen[1] && t.left >= cap[1]) {
                    chosen[1] = &t;
                }
            }
            if (!chosen[0] || !chosen[1]) { continue; }
            for (std::size_t b = 0; b < 2; ++b) {
                std::byte* at         = chosen[b]->at;
                const std::uintptr_t rk = chosen[b]->region;
                chosen[b]->at += cap[b];
                chosen[b]->left -= cap[b];
                std::memcpy(at, src_ptr[b], len[b]);
                auto& blob         = blobs[b];
                blob.origin        = blob.extents.empty() ? blob.origin : blob.extents;
                blob.origin_stored = 0;
                blob.extents.clear();
                blob.pinned        = at;
                blob.pinned_device = backing.pinned_device_alias(at, len[b]);
                blob.pinned_region = rk;
                blob.pal2_bytes    = raw_use[b] ? 0 : len[b];
                fxs_pool->slots.push_back(FxsHostSlot{
                    at, backing.pinned_device_alias(at, cap[b]), rk, cap[b], cls[b],
                    std::int32_t(bank), std::int32_t(expert), std::int8_t(b)});
                raw_total += raw_bytes;
                stored_total += len[b];
            }
            ++filled_experts;
        }
        close_fds();

        // Any leftover tail space >= normal_bytes becomes extra free normal blob swap slots.
        for (;;) {
            const auto [at, rk] = alloc_tail(normal_bytes);
            if (!at) { break; }
            const auto idx = std::int32_t(fxs_pool->slots.size());
            fxs_pool->slots.push_back(FxsHostSlot{
                at, backing.pinned_device_alias(at, normal_bytes), rk, normal_bytes, 0u, -1, -1, -1});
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
                     "%zu blob swap slots (%zu free normal + %zu free large), "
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
