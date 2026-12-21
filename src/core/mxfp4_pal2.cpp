#include "core/mxfp4_pal2.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <vector>

namespace ninfer {
namespace {

static_assert(std::endian::native == std::endian::little);

[[nodiscard]] std::uint32_t popcount_bytes(const std::uint8_t* data, std::uint32_t bytes) noexcept {
    std::uint32_t total = 0;
    std::uint32_t i     = 0;
    for (; i + 8 <= bytes; i += 8) {
        std::uint64_t word = 0;
        std::memcpy(&word, data + i, 8);
        total += std::uint32_t(std::popcount(word));
    }
    for (; i < bytes; ++i) {
        total += std::uint32_t(std::popcount(data[i]));
    }
    return total;
}

[[nodiscard]] bool check_header_geometry(const Mxfp4Pal2Header& header,
                                         std::uint32_t stored_bytes,
                                         std::uint32_t raw_bytes) noexcept {
    if (!mxfp4_pal2_codable(raw_bytes)) { return false; }
    if (header.magic != kMxfp4Pal2Magic) { return false; }
    if ((header.flags & ~kMxfp4Pal2FlagRaw) != 0) { return false; }
    if (header.reserved[0] != 0 || header.reserved[1] != 0 || header.reserved[2] != 0) {
        return false;
    }
    const std::uint32_t blocks = raw_bytes / kMxfp4Pal2BlockBytes;
    if (header.flags & kMxfp4Pal2FlagRaw) {
        return header.esc_count == 0 &&
               stored_bytes == mxfp4_pal2_stored_bytes(blocks, 0, header.flags);
    }
    if (header.esc_count > blocks) { return false; }
    return stored_bytes == mxfp4_pal2_stored_bytes(blocks, header.esc_count, header.flags);
}

[[nodiscard]] bool verify_round_trip(const std::uint8_t* source, std::uint32_t raw_bytes,
                                     const std::uint8_t* stored, std::uint32_t stored_bytes) {
    const auto header = mxfp4_pal2_header(stored, stored_bytes, raw_bytes);
    if (!header) { return false; }
    const std::uint32_t blocks = raw_bytes / kMxfp4Pal2BlockBytes;
    const std::uint8_t* nibbles =
        stored + mxfp4_pal2_nibble_offset(blocks, header->esc_count, header->flags);
    if (header->flags & kMxfp4Pal2FlagRaw) {
        const std::uint8_t* scales = stored + kMxfp4Pal2HeaderBytes;
        for (std::uint32_t i = 0; i < blocks; ++i) {
            const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
            if (src[0] != scales[i]) { return false; }
            if (std::memcmp(src + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                            kMxfp4Pal2NibbleBytes) != 0) {
                return false;
            }
        }
        return true;
    }
    const std::uint8_t* indices = stored + mxfp4_pal2_index_offset();
    const std::uint8_t* bitmap  = stored + mxfp4_pal2_bitmap_offset(blocks);
    const std::uint8_t* escapes = stored + mxfp4_pal2_escape_offset(blocks);
    std::uint32_t esc_pos       = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
        const bool is_esc       = ((bitmap[i >> 3] >> (i & 7)) & 1u) != 0;
        const std::uint8_t scale =
            is_esc ? escapes[esc_pos++]
                   : header->palette[(indices[i >> 2] >> (2 * (i & 3))) & 3u];
        if (src[0] != scale) { return false; }
        if (std::memcmp(src + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                        kMxfp4Pal2NibbleBytes) != 0) {
            return false;
        }
    }
    return esc_pos == header->esc_count;
}

} // namespace

std::uint32_t mxfp4_pal2_prefix_escapes(const std::uint8_t* bitmap,
                                        std::uint32_t block_end) noexcept {
    const std::uint32_t full_bytes = block_end >> 3;
    std::uint32_t total            = popcount_bytes(bitmap, full_bytes);
    const std::uint32_t rem        = block_end & 7u;
    if (rem != 0) {
        total += std::uint32_t(std::popcount(static_cast<std::uint8_t>(
            bitmap[full_bytes] & ((1u << rem) - 1u))));
    }
    return total;
}

std::uint32_t mxfp4_pal2_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                std::uint8_t* destination, bool force_raw_scales) {
    if (!source || !destination || !mxfp4_pal2_codable(raw_bytes)) { return 0; }
    const std::uint32_t blocks = raw_bytes / kMxfp4Pal2BlockBytes;

    std::array<std::uint32_t, 256> hist{};
    for (std::uint32_t i = 0; i < blocks; ++i) {
        ++hist[source[std::size_t(i) * kMxfp4Pal2BlockBytes]];
    }

    std::array<int, 256> order{};
    for (int i = 0; i < 256; ++i) { order[std::size_t(i)] = i; }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return hist[std::size_t(a)] > hist[std::size_t(b)];
    });

    Mxfp4Pal2Header header{};
    header.magic = kMxfp4Pal2Magic;
    std::array<int, 256> lut;
    lut.fill(-1);
    for (int slot = 0; slot < 4; ++slot) {
        const int exp = hist[std::size_t(order[std::size_t(slot)])] > 0
                            ? order[std::size_t(slot)]
                            : 0;
        header.palette[slot] = static_cast<std::uint8_t>(exp);
        if (hist[std::size_t(order[std::size_t(slot)])] > 0) {
            lut[std::size_t(exp)] = slot;
        }
    }

    std::uint32_t esc_count = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        if (lut[source[std::size_t(i) * kMxfp4Pal2BlockBytes]] < 0) { ++esc_count; }
    }

    const std::uint32_t idx_bytes = mxfp4_pal2_index_bytes(blocks);
    const std::uint32_t bm_bytes  = mxfp4_pal2_bitmap_bytes(blocks);
    const std::uint32_t scale_sec = idx_bytes + bm_bytes + esc_count;
    // Trigger raw-scales fallback when scale section >= blocks - 16 (98,288 B for 98,304 blocks).
    const bool use_raw_scales =
        force_raw_scales || (blocks > kMxfp4Pal2HeaderBytes && scale_sec >= blocks - kMxfp4Pal2HeaderBytes) ||
        (blocks <= kMxfp4Pal2HeaderBytes && scale_sec >= blocks);

    if (use_raw_scales) {
        header.flags     = kMxfp4Pal2FlagRaw;
        header.esc_count = 0;
        std::memcpy(destination, &header, sizeof(header));
        std::uint8_t* scales  = destination + kMxfp4Pal2HeaderBytes;
        std::uint8_t* nibbles = scales + blocks;
        for (std::uint32_t i = 0; i < blocks; ++i) {
            const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
            scales[i]               = src[0];
            std::memcpy(nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes, src + 1,
                        kMxfp4Pal2NibbleBytes);
        }
        const std::uint32_t stored = mxfp4_pal2_stored_bytes(blocks, 0, header.flags);
        return verify_round_trip(source, raw_bytes, destination, stored) ? stored : 0;
    }

    header.flags     = 0;
    header.esc_count = esc_count;
    std::memcpy(destination, &header, sizeof(header));
    std::uint8_t* indices = destination + mxfp4_pal2_index_offset();
    std::uint8_t* bitmap  = destination + mxfp4_pal2_bitmap_offset(blocks);
    std::uint8_t* escapes = destination + mxfp4_pal2_escape_offset(blocks);
    std::uint8_t* nibbles = escapes + esc_count;
    std::memset(indices, 0, idx_bytes);
    std::memset(bitmap, 0, bm_bytes);

    std::uint32_t esc_pos = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
        const int slot          = lut[src[0]];
        if (slot < 0) {
            bitmap[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7u));
            escapes[esc_pos++] = src[0];
        } else {
            indices[i >> 2] |= static_cast<std::uint8_t>(slot << (2u * (i & 3u)));
        }
        std::memcpy(nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes, src + 1,
                    kMxfp4Pal2NibbleBytes);
    }
    if (esc_pos != esc_count) { return 0; }
    const std::uint32_t stored = mxfp4_pal2_stored_bytes(blocks, esc_count, header.flags);
    return verify_round_trip(source, raw_bytes, destination, stored) ? stored : 0;
}

std::optional<Mxfp4Pal2Header> mxfp4_pal2_header_fast(const std::uint8_t* stored,
                                                      std::uint32_t stored_bytes,
                                                      std::uint32_t raw_bytes) {
    if (!stored || stored_bytes < sizeof(Mxfp4Pal2Header)) { return std::nullopt; }
    Mxfp4Pal2Header header{};
    std::memcpy(&header, stored, sizeof(header));
    if (!check_header_geometry(header, stored_bytes, raw_bytes)) { return std::nullopt; }
    return header;
}

std::optional<Mxfp4Pal2Header> mxfp4_pal2_header(const std::uint8_t* stored,
                                                 std::uint32_t stored_bytes,
                                                 std::uint32_t raw_bytes) {
    const auto header = mxfp4_pal2_header_fast(stored, stored_bytes, raw_bytes);
    if (!header) { return std::nullopt; }
    if (header->flags & kMxfp4Pal2FlagRaw) { return header; }
    const std::uint32_t blocks  = raw_bytes / kMxfp4Pal2BlockBytes;
    const std::uint8_t* bitmap  = stored + mxfp4_pal2_bitmap_offset(blocks);
    const std::uint32_t bm_bytes = mxfp4_pal2_bitmap_bytes(blocks);
    if (popcount_bytes(bitmap, bm_bytes) != header->esc_count) { return std::nullopt; }
    return header;
}

bool mxfp4_pal2_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                       std::uint8_t* destination, std::uint32_t raw_bytes) {
    if (!destination) { return false; }
    const auto header = mxfp4_pal2_header(stored, stored_bytes, raw_bytes);
    if (!header) { return false; }
    const std::uint32_t blocks = raw_bytes / kMxfp4Pal2BlockBytes;
    const std::uint8_t* nibbles =
        stored + mxfp4_pal2_nibble_offset(blocks, header->esc_count, header->flags);
    if (header->flags & kMxfp4Pal2FlagRaw) {
        const std::uint8_t* scales = stored + kMxfp4Pal2HeaderBytes;
        for (std::uint32_t i = 0; i < blocks; ++i) {
            std::uint8_t* dst = destination + std::size_t(i) * kMxfp4Pal2BlockBytes;
            dst[0]            = scales[i];
            std::memcpy(dst + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                        kMxfp4Pal2NibbleBytes);
        }
        return true;
    }
    const std::uint8_t* indices = stored + mxfp4_pal2_index_offset();
    const std::uint8_t* bitmap  = stored + mxfp4_pal2_bitmap_offset(blocks);
    const std::uint8_t* escapes = stored + mxfp4_pal2_escape_offset(blocks);
    std::uint32_t esc_pos       = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        std::uint8_t* dst = destination + std::size_t(i) * kMxfp4Pal2BlockBytes;
        const bool is_esc = ((bitmap[i >> 3] >> (i & 7)) & 1u) != 0;
        dst[0]            = is_esc ? escapes[esc_pos++]
                                   : header->palette[(indices[i >> 2] >> (2 * (i & 3))) & 3u];
        std::memcpy(dst + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                    kMxfp4Pal2NibbleBytes);
    }
    return esc_pos == header->esc_count;
}

} // namespace ninfer
