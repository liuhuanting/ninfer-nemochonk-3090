#include "models/mistral5/rans_experts.h"

#include "core/compressed_arena.h"
#include "core/mxfp4_rans.h"
#include "models/expert_profile.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

namespace ninfer::models::mistral5 {
namespace {

constexpr std::uint64_t kSidecarMinFree = 60ULL << 30;
constexpr std::size_t kReadyCap         = 48;

struct SidecarHeader {
    char magic[8];
    std::uint32_t version, blobs;
    std::uint64_t raw_bytes;
    std::uint8_t artifact[16];
    std::uint64_t file_bytes, payload, total;
    std::uint8_t reserved[192];
};
static_assert(sizeof(SidecarHeader) == 256);
constexpr char kSidecarMagic[8] = {'N', 'M', 'R', '1', 'S', 'I', 'D', 'E'};

struct SidecarEntry {
    std::uint64_t offset = 0;
    std::uint32_t stored = 0, raw_flag = 0;
};
static_assert(sizeof(SidecarEntry) == 16);

[[nodiscard]] std::string artifact_key(const artifact::ArtifactId& id, std::uint64_t bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    for (const std::byte b : id) {
        out += kHex[std::uint8_t(b) >> 4];
        out += kHex[std::uint8_t(b) & 15];
    }
    return out + "-" + std::to_string(bytes);
}

void pread_all(int fd, void* dst, std::size_t bytes, std::uint64_t offset) {
    auto* at = static_cast<std::uint8_t*>(dst);
    while (bytes) {
        const ssize_t got = ::pread(fd, at, bytes, static_cast<off_t>(offset));
        if (got < 0 && errno == EINTR) { continue; }
        if (got <= 0) { throw std::runtime_error("NMR1: short file read"); }
        at += got;
        offset += std::uint64_t(got);
        bytes -= std::size_t(got);
    }
}

void pwrite_all(int fd, const void* src, std::size_t bytes, std::uint64_t offset) {
    const auto* at = static_cast<const std::uint8_t*>(src);
    while (bytes) {
        const ssize_t put = ::pwrite(fd, at, bytes, static_cast<off_t>(offset));
        if (put < 0 && errno == EINTR) { continue; }
        if (put <= 0) { throw std::runtime_error("NMR1: short file write"); }
        at += put;
        offset += std::uint64_t(put);
        bytes -= std::size_t(put);
    }
}

struct Fd {
    int fd = -1;
    explicit Fd(const std::filesystem::path& path, int flags)
        : fd(::open(path.c_str(), flags | O_CLOEXEC, 0644)) {}
    ~Fd() { close(); }
    void close() {
        if (fd >= 0) { ::close(fd); }
        fd = -1;
    }
    Fd(const Fd&)            = delete;
    Fd& operator=(const Fd&) = delete;
    [[nodiscard]] bool ok() const noexcept { return fd >= 0; }
};

// Every routed blob in census order (bank, then w1/w2, then expert).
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
                if (blob.bytes != refs.raw_bytes || !mxfp4_rans_codable(blob.bytes)) {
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

[[nodiscard]] std::optional<std::vector<SidecarEntry>>
read_sidecar(const std::filesystem::path& path, const artifact::Reader& reader,
             std::uint32_t blobs, std::uint32_t raw_bytes) {
    Fd file(path, O_RDONLY);
    if (!file.ok()) { return std::nullopt; }
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || size < sizeof(SidecarHeader)) { return std::nullopt; }
    SidecarHeader header{};
    try {
        pread_all(file.fd, &header, sizeof header, 0);
    } catch (...) { return std::nullopt; }
    const auto& id = reader.artifact_id();
    if (std::memcmp(header.magic, kSidecarMagic, 8) != 0 || header.version != 1 ||
        header.blobs != blobs || header.raw_bytes != raw_bytes ||
        std::memcmp(header.artifact, id.data(), 16) != 0 ||
        header.file_bytes != reader.file_bytes() || header.total != size ||
        header.payload < sizeof header + std::uint64_t(blobs) * sizeof(SidecarEntry) ||
        header.payload % 4096 != 0) {
        return std::nullopt;
    }
    std::vector<SidecarEntry> entries(blobs);
    try {
        pread_all(file.fd, entries.data(), entries.size() * sizeof(SidecarEntry),
                  sizeof header);
    } catch (...) { return std::nullopt; }
    for (const auto& entry : entries) {
        if (entry.offset < header.payload || entry.offset % 256 != 0 ||
            entry.offset + entry.stored > header.total || entry.stored > raw_bytes ||
            (entry.raw_flag != 0) != (entry.stored == raw_bytes)) {
            return std::nullopt;
        }
    }
    return entries;
}

// Encodes every blob (verifying each round trip) and streams the sidecar out in index
// order. Throws on a verification mismatch; IO failures also throw and are caught by the
// caller, which then simply serves without a sidecar.
[[nodiscard]] std::vector<SidecarEntry>
build_sidecar(const std::filesystem::path& path, const artifact::Reader& reader,
              const Refs& refs, const std::vector<int>& fds) {
    const std::uint32_t total = std::uint32_t(refs.blobs.size());
    const std::uint64_t payload =
        (sizeof(SidecarHeader) + std::uint64_t(total) * sizeof(SidecarEntry) + 4095) / 4096 *
        4096;
    const auto tmp = path.string() + ".tmp";
    Fd out(tmp, O_WRONLY | O_CREAT | O_TRUNC);
    if (!out.ok()) { throw std::runtime_error("NMR1: cannot create sidecar"); }
    std::atomic<std::uint32_t> next{0};
    std::mutex mutex;
    std::condition_variable ready_cv;
    std::map<std::uint32_t, std::vector<std::uint8_t>> ready;
    std::exception_ptr failure;
    const unsigned workers_n = std::clamp(std::thread::hardware_concurrency(), 1u, 6u);
    std::vector<std::thread> workers;
    for (unsigned w = 0; w < workers_n; ++w) {
        workers.emplace_back([&] {
            std::vector<std::uint8_t> raw(refs.raw_bytes), wire(refs.raw_bytes),
                check(refs.raw_bytes);
            try {
                for (;;) {
                    const std::uint32_t i = next.fetch_add(1);
                    if (i >= total) { return; }
                    const ExpertBlob& blob = *refs.blobs[i];
                    const std::uint8_t* source = blob.pinned
                        ? static_cast<const std::uint8_t*>(blob.pinned)
                        : (read_raw(blob, fds, raw.data()), raw.data());
                    const std::uint32_t stored =
                        mxfp4_rans_encode(source, refs.raw_bytes, wire.data());
                    if (!mxfp4_rans_decode(wire.data(), stored, check.data(),
                                           refs.raw_bytes) ||
                        std::memcmp(check.data(), source, refs.raw_bytes) != 0) {
                        throw std::runtime_error("NMR1: verification failed");
                    }
                    std::vector<std::uint8_t> bytes(wire.begin(), wire.begin() + stored);
                    std::unique_lock lock(mutex);
                    ready_cv.wait(lock, [&] { return ready.size() < kReadyCap || failure; });
                    if (failure) { return; }
                    ready.emplace(i, std::move(bytes));
                    lock.unlock();
                    ready_cv.notify_all();
                }
            } catch (...) {
                std::lock_guard lock(mutex);
                if (!failure) { failure = std::current_exception(); }
                ready_cv.notify_all();
            }
        });
    }
    std::vector<SidecarEntry> entries(total);
    std::uint64_t offset = payload;
    std::vector<std::uint8_t> zeros(256, 0);
    for (std::uint32_t i = 0; i < total; ++i) {
        std::vector<std::uint8_t> bytes;
        {
            std::unique_lock lock(mutex);
            ready_cv.wait(lock, [&] { return failure || ready.contains(i); });
            if (failure) { break; }
            bytes = std::move(ready.at(i));
            ready.erase(i);
        }
        ready_cv.notify_all();
        entries[i] = {offset, std::uint32_t(bytes.size()),
                      std::uint32_t(bytes.size() == refs.raw_bytes)};
        pwrite_all(out.fd, bytes.data(), bytes.size(), offset);
        offset += bytes.size();
        const std::uint64_t pad = CompressedArena::round(bytes.size()) - bytes.size();
        if (pad) { pwrite_all(out.fd, zeros.data(), std::size_t(pad), offset); }
        offset += pad;
        if ((i + 1) % 4096 == 0 || i + 1 == total) {
            std::fprintf(stderr, "Mistral 5: NMR1 sidecar %u/%u blobs\n", i + 1, total);
        }
    }
    for (auto& worker : workers) { worker.join(); }
    if (failure) {
        std::filesystem::remove(tmp);
        std::rethrow_exception(failure);
    }
    SidecarHeader header{};
    std::memcpy(header.magic, kSidecarMagic, 8);
    header.version    = 1;
    header.blobs      = total;
    header.raw_bytes  = refs.raw_bytes;
    std::memcpy(header.artifact, reader.artifact_id().data(), 16);
    header.file_bytes = reader.file_bytes();
    header.payload    = payload;
    header.total      = offset;
    pwrite_all(out.fd, &header, sizeof header, 0);
    pwrite_all(out.fd, entries.data(), entries.size() * sizeof(SidecarEntry), sizeof header);
    if (::fsync(out.fd) != 0) { throw std::runtime_error("NMR1: sidecar fsync failed"); }
    out.close();
    std::filesystem::rename(tmp, path);
    return entries;
}

} // namespace

void rans_compress_experts(const artifact::Reader& reader,
                           const artifact::MaterializedArtifact& backing,
                           std::vector<ExpertBanks>& banks,
                           std::vector<std::filesystem::path>& files,
                           const std::filesystem::path& routing_profile,
                           const std::filesystem::path& cache_dir,
                           std::optional<std::uint64_t> assumed_cache) {
    const auto refs = collect(banks);
    if (!refs) {
        std::fprintf(stderr, "Mistral 5: NMR1 skipped (expert shape is not codable)\n");
        return;
    }
    const std::uint32_t raw_bytes = refs->raw_bytes;
    // Validate the pinned layout before touching a byte: per registration the pinned
    // expert blobs must be one sequence with only alignment padding between them.
    struct Region {
        std::uintptr_t key;
        std::vector<ExpertBlob*> pinned;
        std::byte* first;
        std::byte* end;
    };
    std::map<std::uintptr_t, Region> regions;
    for (ExpertBlob* blob : refs->blobs) {
        if (!blob->pinned) { continue; }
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
                std::fprintf(stderr, "Mistral 5: NMR1 skipped (pinned layout is not one "
                                     "expert sequence)\n");
                return;
            }
            region.end = at + blob->bytes;
        }
    }

    std::vector<int> fds;
    for (const auto& file : files) { fds.push_back(::open(file.c_str(), O_RDONLY | O_CLOEXEC)); }
    const auto close_fds = [&] {
        for (int fd : fds) {
            if (fd >= 0) { ::close(fd); }
        }
    };

    std::optional<std::vector<SidecarEntry>> entries;
    std::filesystem::path sidecar;
    int sidecar_fd = -1;
    if (!cache_dir.empty()) {
        std::error_code ec;
        const auto dir = cache_dir / artifact_key(reader.artifact_id(), reader.file_bytes());
        std::filesystem::create_directories(dir, ec);
        sidecar = dir / "experts.nmr1";
        entries = read_sidecar(sidecar, reader, std::uint32_t(refs->blobs.size()), raw_bytes);
        if (entries) {
            std::fprintf(stderr, "Mistral 5: NMR1 sidecar %s loaded\n", sidecar.c_str());
        } else if (!ec && std::filesystem::space(dir, ec).available >= kSidecarMinFree) {
            try {
                entries = build_sidecar(sidecar, reader, *refs, fds);
                std::fprintf(stderr, "Mistral 5: NMR1 sidecar %s built (%llu bytes)\n",
                             sidecar.c_str(),
                             static_cast<unsigned long long>(
                                 std::filesystem::file_size(sidecar)));
            } catch (const std::exception& error) {
                std::fprintf(stderr, "Mistral 5: NMR1 sidecar not built (%s)\n", error.what());
                entries.reset();
            }
        } else {
            std::fprintf(stderr, "Mistral 5: NMR1 sidecar skipped (under 60 GiB free)\n");
        }
        if (entries) {
            sidecar_fd = ::open(sidecar.c_str(), O_RDONLY | O_CLOEXEC);
            if (sidecar_fd < 0) { entries.reset(); }
        }
    }
    std::size_t sidecar_file = files.size();
    if (entries) { files.push_back(sidecar); }

    std::map<const ExpertBlob*, std::uint32_t> index_of;
    for (std::uint32_t i = 0; i < refs->blobs.size(); ++i) { index_of[refs->blobs[i]] = i; }

    std::vector<std::uint8_t> wire(raw_bytes), raw_tmp(raw_bytes);
    std::uint64_t stored_total = 0;
    struct Tail {
        std::byte* at;
        std::uint64_t left;
        std::uintptr_t region;
    };
    std::vector<Tail> tails;
    // Phase 1: compact every pinned blob in address order within its registration.
    for (auto& [key, region] : regions) {
        std::byte* cursor = region.first;
        for (std::size_t i = 0; i < region.pinned.size(); ++i) {
            ExpertBlob* blob = region.pinned[i];
            // The write cursor may never pass the next blob's start: rounding a nearly
            // incompressible blob up to 256 could otherwise eat its neighbour (and, at
            // the region's end, the block's). Savings on this artifact are ~150 KiB a
            // blob, so the guard is insurance, but cheap insurance.
            std::byte* const limit =
                i + 1 < region.pinned.size()
                    ? const_cast<std::byte*>(
                          static_cast<const std::byte*>(region.pinned[i + 1]->pinned))
                    : region.end;
            std::uint32_t stored = 0;
            if (entries) {
                const auto& entry = (*entries)[index_of[blob]];
                const std::uint64_t written = entry.raw_flag ? raw_bytes : entry.stored;
                if (cursor + written > limit) { break; }
                if (!entry.raw_flag) {
                    pread_all(sidecar_fd, cursor, entry.stored, entry.offset);
                    stored = entry.stored;
                    blob->origin = {{sidecar_file, entry.offset, entry.stored}};
                    blob->origin_stored = entry.stored;
                } else {
                    std::memmove(cursor, const_cast<const void*>(blob->pinned), raw_bytes);
                    blob->origin = {{sidecar_file, entry.offset, entry.stored}};
                    blob->origin_stored = 0;
                }
            } else {
                stored = mxfp4_rans_encode(static_cast<const std::uint8_t*>(blob->pinned),
                                           raw_bytes, wire.data());
                const std::uint64_t written = stored == raw_bytes ? raw_bytes : stored;
                if (cursor + written > limit) { break; }
                if (stored == raw_bytes) {
                    std::memmove(cursor, const_cast<const void*>(blob->pinned), raw_bytes);
                    stored = 0;
                } else {
                    std::memcpy(cursor, wire.data(), stored);
                }
            }
            const std::uint64_t written = stored ? stored : raw_bytes;
            blob->pinned        = cursor;
            blob->pinned_device = backing.pinned_device_alias(cursor, written);
            blob->pinned_region =
                reinterpret_cast<std::uintptr_t>(backing.pinned_registration(cursor));
            blob->stored_bytes = stored;
            stored_total += written;
            cursor += CompressedArena::round(written);
        }
        if (region.end > cursor) {
            tails.push_back({cursor, std::uint64_t(region.end - cursor), key});
        }
    }
    // Phase 2: fill the freed tails with the next experts of the pinning order.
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
            const auto mid =
                order.begin() + std::ptrdiff_t(std::min(skip, order.size()));
            std::reverse(order.begin(), mid);
            std::rotate(order.begin(), mid, order.end());
        } else {
            for (std::uint32_t bank = 0; bank < banks.size(); ++bank) {
                for (std::uint32_t e = 0; e < refs->experts; ++e) { order.emplace_back(bank, e); }
            }
        }
    }
    std::size_t filled = 0;
    for (const auto& [bank, expert] : order) {
        for (std::size_t b = 0; b < 2; ++b) {
            ExpertBlob& blob = banks[bank].delivery.experts[expert][b];
            if (blob.pinned) { continue; }
            const std::uint32_t index =
                (bank * std::uint32_t(refs->experts) + expert) * 2 + std::uint32_t(b);
            std::uint32_t stored = 0;
            const std::uint8_t* staged = nullptr;
            if (entries) {
                const auto& entry = (*entries)[index];
                if (entry.raw_flag) { continue; }
                stored = entry.stored;
            } else {
                read_raw(blob, fds, raw_tmp.data());
                stored = mxfp4_rans_encode(raw_tmp.data(), raw_bytes, wire.data());
                if (stored == raw_bytes) { continue; }
                staged = wire.data();
            }
            Tail* tail = nullptr;
            for (auto& candidate : tails) {
                if (candidate.left >= CompressedArena::round(stored)) {
                    tail = &candidate;
                    break;
                }
            }
            if (!tail) { continue; }
            if (entries) {
                pread_all(sidecar_fd, tail->at, stored, (*entries)[index].offset);
                blob.origin = {{sidecar_file, (*entries)[index].offset, stored}};
                blob.origin_stored = stored;
            } else {
                std::memcpy(tail->at, staged, stored);
                blob.origin = blob.extents;
                blob.origin_stored = 0;
            }
            blob.extents.clear();
            blob.pinned        = tail->at;
            blob.pinned_device = backing.pinned_device_alias(tail->at, stored);
            blob.pinned_region =
                reinterpret_cast<std::uintptr_t>(backing.pinned_registration(tail->at));
            blob.stored_bytes = stored;
            stored_total += stored;
            ++filled;
            tail->at += CompressedArena::round(stored);
            tail->left -= CompressedArena::round(stored);
        }
    }
    // Phase 3: cold blobs read compressed from the sidecar when there is one.
    if (entries) {
        for (std::uint32_t i = 0; i < refs->blobs.size(); ++i) {
            ExpertBlob& blob = *refs->blobs[i];
            if (blob.pinned || (*entries)[i].raw_flag) { continue; }
            blob.extents = {{sidecar_file, (*entries)[i].offset, (*entries)[i].stored}};
            blob.stored_bytes = (*entries)[i].stored;
        }
    }
    if (sidecar_fd >= 0) { ::close(sidecar_fd); }
    close_fds();
    std::size_t complete = 0, ssd_only = 0;
    for (const auto& bank : banks) {
        for (const auto& expert : bank.delivery.experts) {
            const bool pinned = std::all_of(expert.begin(), expert.end(), [](const auto& b) {
                return b.pinned != nullptr;
            });
            complete += pinned;
            ssd_only += !pinned;
        }
    }
    std::fprintf(stderr,
                 "Mistral 5: NMR1 host arena %zu complete pinned experts (+%zu filled), "
                 "%.1f MiB stored, %zu experts still file-backed\n",
                 complete, filled, double(stored_total) / 1048576, ssd_only);
}

constexpr char kNmr2SidecarMagic[8] = {'N', 'M', 'R', '2', 'S', 'I', 'D', 'E'};

void nmr2_attach_cold_sidecar(const artifact::Reader& reader,
                              std::vector<ExpertBanks>& banks,
                              std::vector<std::filesystem::path>& files,
                              const std::filesystem::path& routing_profile,
                              const std::filesystem::path& cache_dir,
                              std::optional<std::uint64_t> assumed_cache) {
    if (cache_dir.empty()) { return; }
    const auto refs = collect(banks);
    if (!refs || !mxfp4_rans_v2_codable(refs->raw_bytes)) {
        std::fprintf(stderr, "Mistral 5: NMR2 cold sidecar skipped (uncodable shape)\n");
        return;
    }
    const std::uint32_t total     = std::uint32_t(refs->blobs.size());
    const std::uint32_t raw_bytes = refs->raw_bytes;
    std::error_code ec;
    const auto dir = cache_dir / (artifact_key(reader.artifact_id(), reader.file_bytes()) + "-nmr2");
    const auto sidecar = dir / "experts.nmr2";

    const auto try_load = [&]() -> std::optional<std::vector<SidecarEntry>> {
        Fd file(sidecar, O_RDONLY);
        if (!file.ok()) { return std::nullopt; }
        std::error_code fec;
        const auto sz = std::filesystem::file_size(sidecar, fec);
        if (fec || sz < sizeof(SidecarHeader)) { return std::nullopt; }
        SidecarHeader hdr{};
        try { pread_all(file.fd, &hdr, sizeof(hdr), 0); } catch (...) { return std::nullopt; }
        const auto& id = reader.artifact_id();
        if (std::memcmp(hdr.magic, kNmr2SidecarMagic, 8) != 0 || hdr.version != 1 ||
            hdr.blobs != total || hdr.raw_bytes != raw_bytes ||
            std::memcmp(hdr.artifact, id.data(), 16) != 0 ||
            hdr.file_bytes != reader.file_bytes() || hdr.total != sz ||
            hdr.payload < sizeof(SidecarHeader) + std::uint64_t(total) * sizeof(SidecarEntry) ||
            (hdr.payload % 4096) != 0) {
            std::fprintf(stderr, "Mistral 5: NMR2 sidecar %s SHA/header mismatch; raw fallback\n",
                         sidecar.c_str());
            return std::nullopt;
        }
        std::vector<SidecarEntry> entries(total);
        try {
            pread_all(file.fd, entries.data(), entries.size() * sizeof(SidecarEntry), sizeof(hdr));
        } catch (...) { return std::nullopt; }
        for (const auto& e : entries) {
            if (e.raw_flag) {
                if (e.offset != 0 || e.stored != 0) { return std::nullopt; }
                continue;
            }
            if (e.offset < hdr.payload || (e.offset % 256) != 0 ||
                e.stored == 0 || e.stored >= raw_bytes || e.offset + e.stored > hdr.total) {
                return std::nullopt;
            }
        }
        return entries;
    };

    // Compute the exact cold-tail mask: exclude pinned RAM experts and VRAM-locked hot experts.
    std::vector<bool> encode_mask(total, false);
    std::vector<bool> vram_hot(banks.size() * refs->experts, false);
    if (assumed_cache && *assumed_cache > 0) {
        std::vector<std::size_t> widths(banks.size(), refs->experts);
        if (const auto profile = expert_profile(routing_profile, reader.artifact_id(),
                                                "mistral5", widths,
                                                reader.directory().expert_counts)) {
            auto order = pinning_order(*profile, 0);
            std::sort(order.begin(), order.end(), [&](auto a, auto b) {
                const auto x = (*profile)[a.first][a.second], y = (*profile)[b.first][b.second];
                return x == y ? a < b : x > y;
            });
            const std::size_t skip = std::min(std::size_t(*assumed_cache / (2ULL * raw_bytes)),
                                              order.size());
            for (std::size_t i = 0; i < skip; ++i) {
                vram_hot[order[i].first * refs->experts + order[i].second] = true;
            }
        }
    }
    std::size_t target_cold = 0;
    for (std::uint32_t bank = 0; bank < banks.size(); ++bank) {
        for (std::uint32_t e = 0; e < refs->experts; ++e) {
            const bool hot = vram_hot[bank * refs->experts + e];
            for (std::uint32_t b = 0; b < 2; ++b) {
                const std::uint32_t idx = (bank * std::uint32_t(refs->experts) + e) * 2 + b;
                const ExpertBlob& blob = banks[bank].delivery.experts[e][b];
                if (!blob.pinned && !blob.stored_bytes && !hot) {
                    encode_mask[idx] = true;
                    ++target_cold;
                }
            }
        }
    }

    std::optional<std::vector<SidecarEntry>> entries = try_load();
    if (entries) {
        std::fprintf(stderr, "Mistral 5: NMR2 cold sidecar %s loaded\n", sidecar.c_str());
    } else {
        std::filesystem::create_directories(dir, ec);
        if (ec || std::filesystem::space(dir, ec).available < kSidecarMinFree) {
            std::fprintf(stderr, "Mistral 5: NMR2 cold sidecar skipped (under 60 GiB free)\n");
            return;
        }
        std::vector<int> fds;
        for (const auto& file : files) { fds.push_back(::open(file.c_str(), O_RDONLY | O_CLOEXEC)); }
        const auto close_fds = [&] { for (int fd : fds) if (fd >= 0) ::close(fd); };
        try {
            const std::uint64_t payload =
                (sizeof(SidecarHeader) + std::uint64_t(total) * sizeof(SidecarEntry) + 4095) / 4096 * 4096;
            const auto tmp = sidecar.string() + ".tmp";
            Fd out(tmp, O_WRONLY | O_CREAT | O_TRUNC);
            if (!out.ok()) { throw std::runtime_error("NMR2: cannot create sidecar"); }
            std::vector<std::uint32_t> todo;
            todo.reserve(target_cold);
            for (std::uint32_t i = 0; i < total; ++i) {
                if (encode_mask[i]) { todo.push_back(i); }
            }
            std::atomic<std::size_t> next{0};
            std::mutex mutex;
            std::condition_variable cv;
            std::map<std::size_t, std::vector<std::uint8_t>> ready;
            std::exception_ptr failure;
            const unsigned workers_n = std::clamp(std::thread::hardware_concurrency(), 1u, 6u);
            std::vector<std::thread> workers;
            for (unsigned w = 0; w < workers_n; ++w) {
                workers.emplace_back([&] {
                    std::vector<std::uint8_t> raw(raw_bytes), wire(raw_bytes), check(raw_bytes);
                    try {
                        for (;;) {
                            const std::size_t pos = next.fetch_add(1);
                            if (pos >= todo.size()) { return; }
                            const ExpertBlob& blob = *refs->blobs[todo[pos]];
                            read_raw(blob, fds, raw.data());
                            const std::uint32_t stored =
                                mxfp4_rans_v2_encode(raw.data(), raw_bytes, wire.data());
                            if (!mxfp4_rans_v2_decode(wire.data(), stored, check.data(), raw_bytes) ||
                                std::memcmp(check.data(), raw.data(), raw_bytes) != 0) {
                                throw std::runtime_error("NMR2: round-trip verification failed");
                            }
                            std::vector<std::uint8_t> bytes;
                            if (stored < raw_bytes) {
                                bytes.assign(wire.begin(), wire.begin() + stored);
                            }
                            std::unique_lock lock(mutex);
                            cv.wait(lock, [&] { return ready.size() < kReadyCap || failure; });
                            if (failure) { return; }
                            ready.emplace(pos, std::move(bytes));
                            lock.unlock();
                            cv.notify_all();
                        }
                    } catch (...) {
                        std::lock_guard lock(mutex);
                        if (!failure) { failure = std::current_exception(); }
                        cv.notify_all();
                    }
                });
            }
            std::vector<SidecarEntry> built(total, SidecarEntry{0, 0, 1});
            std::uint64_t offset = payload;
            std::vector<std::uint8_t> zeros(256, 0);
            for (std::size_t pos = 0; pos < todo.size(); ++pos) {
                std::vector<std::uint8_t> bytes;
                {
                    std::unique_lock lock(mutex);
                    cv.wait(lock, [&] { return failure || ready.contains(pos); });
                    if (failure) { break; }
                    bytes = std::move(ready.at(pos));
                    ready.erase(pos);
                }
                cv.notify_all();
                const std::uint32_t idx = todo[pos];
                if (!bytes.empty()) {
                    built[idx] = {offset, std::uint32_t(bytes.size()), 0};
                    pwrite_all(out.fd, bytes.data(), bytes.size(), offset);
                    offset += bytes.size();
                    const std::uint64_t pad = CompressedArena::round(bytes.size()) - bytes.size();
                    if (pad) { pwrite_all(out.fd, zeros.data(), std::size_t(pad), offset); }
                    offset += pad;
                }
                if ((pos + 1) % 512 == 0 || pos + 1 == todo.size()) {
                    std::fprintf(stderr, "Mistral 5: NMR2 cold sidecar %zu/%zu blobs\n",
                                 pos + 1, todo.size());
                }
            }
            for (auto& w : workers) { w.join(); }
            if (failure) {
                std::filesystem::remove(tmp);
                std::rethrow_exception(failure);
            }
            SidecarHeader hdr{};
            std::memcpy(hdr.magic, kNmr2SidecarMagic, 8);
            hdr.version    = 1;
            hdr.blobs      = total;
            hdr.raw_bytes  = raw_bytes;
            std::memcpy(hdr.artifact, reader.artifact_id().data(), 16);
            hdr.file_bytes = reader.file_bytes();
            hdr.payload    = payload;
            hdr.total      = offset;
            pwrite_all(out.fd, &hdr, sizeof(hdr), 0);
            pwrite_all(out.fd, built.data(), built.size() * sizeof(SidecarEntry), sizeof(hdr));
            if (::fsync(out.fd) != 0) { throw std::runtime_error("NMR2: sidecar fsync failed"); }
            out.close();
            std::filesystem::rename(tmp, sidecar);
            entries = std::move(built);
            std::fprintf(stderr, "Mistral 5: NMR2 cold sidecar %s built (%llu bytes, %.2f GiB)\n",
                         sidecar.c_str(), static_cast<unsigned long long>(offset),
                         double(offset) / double(1ULL << 30));
        } catch (const std::exception& err) {
            std::fprintf(stderr, "Mistral 5: NMR2 cold sidecar not built (%s); raw fallback\n",
                         err.what());
            entries.reset();
        }
        close_fds();
    }
    if (!entries) { return; }
    const std::size_t sidecar_file = files.size();
    files.push_back(sidecar);
    std::size_t attached = 0;
    std::uint64_t stored_sum = 0;
    for (std::uint32_t i = 0; i < total; ++i) {
        ExpertBlob& blob = *refs->blobs[i];
        if (blob.pinned || blob.stored_bytes || (*entries)[i].raw_flag) { continue; }
        blob.extents      = {{sidecar_file, (*entries)[i].offset, (*entries)[i].stored}};
        blob.stored_bytes = (*entries)[i].stored;
        blob.rans_version = 2;
        stored_sum += (*entries)[i].stored;
        ++attached;
    }
    const double ratio = attached ? double(stored_sum) / (double(attached) * raw_bytes) : 1.0;
    std::fprintf(stderr,
                 "Mistral 5: NMR2 sidecar-only attached %zu cold SSD-only blobs "
                 "(%.2f GiB, R=%.6f, hot RAM/VRAM untouched)\n",
                 attached, double(stored_sum) / double(1ULL << 30), ratio);
}

} // namespace ninfer::models::mistral5
