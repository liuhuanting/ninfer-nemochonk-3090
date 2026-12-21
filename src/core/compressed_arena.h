#pragma once

// A variable-size byte arena in 256-byte units with best-fit allocation and coalescing
// frees: the bookkeeping for NMR1-compressed expert blobs, whose stored sizes differ blob
// to blob (256-byte packing costs 16 directory bytes and under 128 bytes of padding a blob,
// where 4 KiB packing would waste ~57 MiB over an artifact). Offsets only; the owner maps
// them onto its host or device base. Deterministic: equal requests in equal states take
// equal offsets, so device descriptor addresses built from them replay identically.

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>

namespace ninfer {

class CompressedArena {
public:
    static constexpr std::uint64_t kUnit = 256;

    explicit CompressedArena(std::uint64_t capacity_bytes) : capacity_(round(capacity_bytes)) {
        if (capacity_) { free_.emplace(0, capacity_); }
    }

    [[nodiscard]] static constexpr std::uint64_t round(std::uint64_t bytes) noexcept {
        return (bytes + kUnit - 1) / kUnit * kUnit;
    }

    // The offset of a fresh run holding `bytes` (rounded up to a unit), or nothing when no
    // single free run fits. Best fit: the smallest sufficient run, the lowest offset first.
    [[nodiscard]] std::optional<std::uint64_t> allocate(std::uint64_t bytes) {
        const std::uint64_t need = round(bytes);
        if (need == 0 || need > capacity_) { return std::nullopt; }
        auto best = free_.end();
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            if (it->second >= need && (best == free_.end() || it->second < best->second)) {
                best = it;
            }
        }
        if (best == free_.end()) { return std::nullopt; }
        const std::uint64_t at = best->first, left = best->second - need;
        free_.erase(best);
        if (left) { free_.emplace(at + need, left); }
        used_ += need;
        return at;
    }

    // Marks an exact run used without choosing it (an arena adopted over an existing
    // layout). The run must lie inside one free run.
    void reserve(std::uint64_t offset, std::uint64_t bytes) {
        const std::uint64_t size = round(bytes);
        if (size == 0 || offset % kUnit != 0 || offset + size > capacity_) {
            throw std::invalid_argument("compressed arena: reserve outside the arena");
        }
        auto it = free_.upper_bound(offset);
        if (it == free_.begin()) {
            throw std::invalid_argument("compressed arena: reserve of a used run");
        }
        --it;
        const std::uint64_t begin = it->first, end = begin + it->second;
        if (offset < begin || offset + size > end) {
            throw std::invalid_argument("compressed arena: reserve of a used run");
        }
        free_.erase(it);
        if (offset > begin) { free_.emplace(begin, offset - begin); }
        if (offset + size < end) { free_.emplace(offset + size, end - offset - size); }
        used_ += size;
    }

    // Gives back a run allocate() handed out (`bytes` as passed there), coalescing with any
    // free neighbours. A run outside the arena or overlapping a free one is a caller bug.
    void free(std::uint64_t offset, std::uint64_t bytes) {
        const std::uint64_t size = round(bytes);
        if (size == 0 || offset % kUnit != 0 || offset + size > capacity_ || size > used_) {
            throw std::invalid_argument("compressed arena: free outside the arena");
        }
        used_ -= size;
        std::uint64_t begin = offset, end = offset + size;
        if (auto next = free_.find(end); next != free_.end()) {
            end += next->second;
            free_.erase(next);
        }
        if (auto it = free_.lower_bound(begin); it != free_.begin()) {
            auto prev = std::prev(it);
            if (prev->first + prev->second == begin) {
                begin = prev->first;
                free_.erase(prev);
            } else if (prev->first + prev->second > begin) {
                throw std::invalid_argument("compressed arena: free overlaps a free run");
            }
        }
        free_.emplace(begin, end - begin);
    }

    // Drops every allocation (the compressed tier's answer to memory pressure: its entries
    // are never a sole copy, so forgetting them only costs later misses their slower path).
    void clear() {
        free_.clear();
        if (capacity_) { free_.emplace(0, capacity_); }
        used_ = 0;
    }

    [[nodiscard]] std::uint64_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint64_t used_bytes() const noexcept { return used_; }
    [[nodiscard]] std::uint64_t free_bytes() const noexcept { return capacity_ - used_; }
    [[nodiscard]] std::uint64_t largest_free() const noexcept {
        std::uint64_t most = 0;
        for (const auto& [at, size] : free_) { most = size > most ? size : most; }
        return most;
    }
    [[nodiscard]] std::size_t free_runs() const noexcept { return free_.size(); }

private:
    std::uint64_t capacity_ = 0, used_ = 0;
    std::map<std::uint64_t, std::uint64_t> free_; // offset -> size, coalesced, disjoint
};

} // namespace ninfer
