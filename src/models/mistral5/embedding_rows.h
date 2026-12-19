#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5 {

// Sign and seven mantissa bits are literal; only the exponent has a skewed
// distribution. All operations are on the stored words, including NaN payloads.
class EmbeddingRows {
    static constexpr unsigned scale = 4096, lower = 1u << 23;
    std::array<std::uint16_t, 256> start{}, freq{};
    std::array<std::uint8_t, scale> inverse{};
    std::vector<std::uint32_t> offset;
    std::vector<std::uint8_t> bytes;
    std::size_t width = 0;

public:
    static constexpr std::size_t batch = 128;
    std::size_t size() const {
        return sizeof(*this) + bytes.capacity() + 4 * offset.capacity();
    }
    void* data() { return bytes.data(); }
    std::size_t payload() const { return bytes.size(); }

    bool encode(std::span<const std::uint16_t> words, std::size_t columns) {
        if (!columns || words.empty() || words.size() % columns || words.size_bytes() > UINT32_MAX)
            throw std::invalid_argument("invalid embedding dimensions");
        width = columns;
        std::array<std::uint64_t, 256> hist{};
        for (auto w : words) ++hist[(w >> 7) & 255];
        unsigned used = 0;
        for (auto h : hist) used += h != 0;
        std::uint64_t sum = 0;
        unsigned next = 0, seen = 0;
        for (unsigned e = 0; e < 256; ++e) {
            start[e] = next;
            sum += hist[e];
            seen += hist[e] != 0;
            next = seen + unsigned(sum * (scale - used) / words.size());
            freq[e] = next - start[e];
            for (unsigned i = start[e]; i < next; ++i) inverse[i] = e;
        }
        offset.resize(words.size() / width + 1);
        bytes.clear();
        bytes.reserve(words.size_bytes());
        std::vector<std::uint8_t> tmp(2 * width + 4);
        std::vector<std::uint16_t> check(width);
        for (std::size_t r = 0; r + 1 < offset.size(); ++r) {
            const auto row = words.subspan(r * width, width);
            auto p = tmp.end();
            std::uint32_t x = lower;
            for (std::size_t j = width; j--;) {
                const unsigned e = (row[j] >> 7) & 255, f = freq[e];
                while (x >= (lower / scale * 256) * f) {
                    *--p = std::uint8_t(x);
                    x >>= 8;
                }
                x = (x / f) * scale + x % f + start[e];
            }
            for (int i = 0; i < 4; ++i) {
                *--p = std::uint8_t(x);
                x >>= 8;
            }
            if (bytes.size() + width + (tmp.end() - p) >= words.size_bytes()) return false;
            for (auto w : row) bytes.push_back(std::uint8_t((w >> 8 & 128) | (w & 127)));
            bytes.insert(bytes.end(), p, tmp.end());
            offset[r + 1] = std::uint32_t(bytes.size());
            decode(r, check.data());
            if (std::memcmp(row.data(), check.data(), row.size_bytes()))
                throw std::runtime_error("embedding rANS verification failed");
        }
        bytes.shrink_to_fit();
        return size() + batch * width * 2 < words.size_bytes();
    }

    void decode(std::size_t r, std::uint16_t* dst) const {
        const auto* literals = bytes.data() + offset.at(r);
        auto p = literals + width;
        const auto* end = bytes.data() + offset.at(r + 1);
        std::uint32_t x = 0;
        for (int i = 0; i < 4; ++i) x = x * 256 + *p++;
        for (std::size_t j = 0; j < width; ++j) {
            const unsigned slot = x & (scale - 1), e = inverse[slot], l = literals[j];
            dst[j] = std::uint16_t((l & 128) << 8 | e << 7 | (l & 127));
            x = freq[e] * (x / scale) + slot - start[e];
            while (x < lower) {
                if (p == end) throw std::runtime_error("short embedding row");
                x = x * 256 + *p++;
            }
        }
        if (x != lower || p != end) throw std::runtime_error("invalid embedding row");
    }
    void gather(std::span<const std::int32_t> ids, std::uint16_t* dst) const {
        for (auto id : ids) {
            decode(std::size_t(id), dst);
            dst += width;
        }
    }
};
} // namespace ninfer::models::mistral5
