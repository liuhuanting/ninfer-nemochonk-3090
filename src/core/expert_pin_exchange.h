#pragma once
#include "core/expert_delivery.h"
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ninfer {
// Caller owns both device slots exclusively. Verify all copies before any
// pointer or payload is changed. Publication below performs no allocation.
template<class Download>
void exchange_verified_pins(std::vector<ExpertBlob>& hot, std::vector<ExpertBlob>& cold,
                            Download download) {
    if (hot.empty() || hot.size() != cold.size()) throw std::invalid_argument("pin geometry");
    std::vector<std::vector<std::byte>> rows(hot.size());
    std::vector<std::byte> check;
    for (std::size_t i = 0; i < hot.size(); ++i) {
        const auto& a = hot[i];
        const auto& b = cold[i];
        if (!a.movable_pin || a.pinned != a.movable_pin || a.origin.empty() ||
            b.pinned || b.extents.empty() || a.bytes != b.bytes || !a.bytes)
            throw std::invalid_argument("missing or incompatible pin backing");
        check.resize(a.bytes);
        rows[i].resize(b.bytes);
        download(true, i, check.data());
        if (std::memcmp(check.data(), a.pinned, a.bytes)) throw std::runtime_error("hot slot mismatch");
        download(false, i, rows[i].data());
        download(false, i, check.data());
        if (rows[i] != check) throw std::runtime_error("cold slot mismatch");
    }
    for (std::size_t i = 0; i < hot.size(); ++i) {
        auto& a = hot[i];
        auto& b = cold[i];
        std::memcpy(a.movable_pin, rows[i].data(), a.bytes);
        std::swap(a.pinned, b.pinned);
        std::swap(a.movable_pin, b.movable_pin);
        std::swap(a.pinned_device, b.pinned_device);
        std::swap(a.pinned_region, b.pinned_region);
        a.origin.swap(a.extents);
        b.origin.swap(b.extents);
    }
}
} // namespace ninfer
