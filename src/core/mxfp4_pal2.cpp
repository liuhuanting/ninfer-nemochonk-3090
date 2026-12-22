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

[[nodiscard]] std::uint32_t popcount_bits(const std::uint8_t* data, std::uint32_t begin_bit,
                                          std::uint32_t end_bit) noexcept {
    if (end_bit <= begin_bit) { return 0; }
    std::uint32_t total = 0;
    std::uint32_t bit   = begin_bit;
    if ((bit & 7u) != 0u) {
        const std::uint32_t byte_idx = bit >> 3;
        const std::uint32_t lo       = bit & 7u;
        const std::uint32_t hi       = std::min<std::uint32_t>(8u, lo + (end_bit - bit));
        const std::uint8_t mask =
            static_cast<std::uint8_t>(((1u << (hi - lo)) - 1u) << lo);
        total += std::uint32_t(std::popcount(static_cast<std::uint8_t>(data[byte_idx] & mask)));
        bit += (hi - lo);
    }
    if (bit < end_bit) {
        const std::uint32_t rem_bits   = end_bit - bit;
        const std::uint32_t full_bytes = rem_bits >> 3;
        total += popcount_bytes(data + (bit >> 3), full_bytes);
        bit += full_bytes << 3;
        if (bit < end_bit) {
            const std::uint32_t tail = end_bit - bit;
            const std::uint8_t mask  = static_cast<std::uint8_t>((1u << tail) - 1u);
            total += std::uint32_t(
                std::popcount(static_cast<std::uint8_t>(data[bit >> 3] & mask)));
        }
    }
    return total;
}

[[nodiscard]] bool trailing_bits_zero(const std::uint8_t* data, std::uint32_t valid_bits,
                                      std::uint32_t total_bytes) noexcept {
    const std::uint32_t total_bits = total_bytes * 8u;
    if (valid_bits > total_bits) { return false; }
    if (valid_bits == total_bits) { return true; }
    const std::uint32_t first_byte = valid_bits >> 3;
    const std::uint32_t rem        = valid_bits & 7u;
    std::uint32_t i                = first_byte;
    if (rem != 0u) {
        const std::uint8_t high_mask = static_cast<std::uint8_t>(~((1u << rem) - 1u));
        if ((data[i] & high_mask) != 0u) { return false; }
        ++i;
    }
    for (; i < total_bytes; ++i) {
        if (data[i] != 0u) { return false; }
    }
    return true;
}

[[nodiscard]] bool bytes_all_zero(const std::uint8_t* data, std::uint32_t count) noexcept {
    for (std::uint32_t i = 0; i < count; ++i) {
        if (data[i] != 0u) { return false; }
    }
    return true;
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

[[nodiscard]] bool check_pal1_geometry(const Mxfp4Pal1Header& header,
                                       std::uint32_t stored_bytes,
                                       std::uint32_t raw_bytes) noexcept {
    if (!mxfp4_pal1_codable(raw_bytes)) { return false; }
    const std::uint32_t blocks = raw_bytes / kMxfp4Pal2BlockBytes;
    return header.blocks == blocks &&
           mxfp4_pal1_blocks_from_stored(header, stored_bytes) == blocks;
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

[[nodiscard]] bool verify_pal1_round_trip(const std::uint8_t* source, std::uint32_t raw_bytes,
                                          const std::uint8_t* stored, std::uint32_t stored_bytes) {
    const auto header = mxfp4_pal1_header(stored, stored_bytes, raw_bytes);
    if (!header) { return false; }
    const std::uint32_t blocks = header->blocks;
    const std::uint8_t* nibbles =
        stored + mxfp4_pal1_nibble_offset(blocks, header->b1_bits, header->esc_count, header->flags);
    if (header->flags & kMxfp4Pal1FlagRaw) {
        const std::uint8_t* scales = stored + kMxfp4Pal1HeaderBytes;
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
    const std::uint8_t* b0      = stored + mxfp4_pal1_b0_offset(blocks);
    const std::uint8_t* b1      = stored + mxfp4_pal1_b1_offset(blocks);
    const std::uint8_t* escapes = stored + mxfp4_pal1_escape_offset(blocks, header->b1_bits);
    std::uint32_t r1 = 0, r2 = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
        std::uint8_t scale      = header->palette[0];
        if (((b0[i >> 3] >> (i & 7u)) & 1u) != 0u) {
            const bool is_esc = ((b1[r1 >> 3] >> (r1 & 7u)) & 1u) != 0u;
            ++r1;
            scale = is_esc ? escapes[r2++] : header->palette[1];
        }
        if (src[0] != scale) { return false; }
        if (std::memcmp(src + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                        kMxfp4Pal2NibbleBytes) != 0) {
            return false;
        }
    }
    return r1 == header->b1_bits && r2 == header->esc_count;
}

} // namespace

// ---- PAL2-bitmap implementation ----------------------------------------------------------------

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
    const std::uint32_t blocks   = raw_bytes / kMxfp4Pal2BlockBytes;
    const std::uint8_t* bitmap   = stored + mxfp4_pal2_bitmap_offset(blocks);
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

// ---- PAL1-2level implementation ----------------------------------------------------------------

std::uint32_t mxfp4_pal1_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                std::uint8_t* destination, bool force_raw_scales) {
    if (!source || !destination || !mxfp4_pal1_codable(raw_bytes)) { return 0; }
    const std::uint32_t blocks = raw_bytes / kMxfp4Pal2BlockBytes;

    std::array<std::uint32_t, 256> hist{};
    for (std::uint32_t i = 0; i < blocks; ++i) {
        ++hist[source[std::size_t(i) * kMxfp4Pal2BlockBytes]];
    }

    int top0 = 0, top1 = 1;
    std::uint32_t cnt0 = 0, cnt1 = 0;
    for (int v = 0; v < 256; ++v) {
        const std::uint32_t c = hist[std::size_t(v)];
        if (c > cnt0) {
            top1 = top0;
            cnt1 = cnt0;
            top0 = v;
            cnt0 = c;
        } else if (c > cnt1) {
            top1 = v;
            cnt1 = c;
        }
    }
    if (cnt1 == 0) { top1 = top0; }

    const std::uint8_t p0        = static_cast<std::uint8_t>(top0);
    const std::uint8_t p1        = static_cast<std::uint8_t>(top1);
    const std::uint32_t b1_bits  = blocks - cnt0;
    const std::uint32_t esc_count = (p1 == p0) ? 0u : (b1_bits - cnt1);

    const std::uint32_t normal_stored =
        mxfp4_pal1_stored_bytes(blocks, b1_bits, esc_count, 0u);
    const bool use_raw_scales = force_raw_scales || normal_stored >= raw_bytes;

    Mxfp4Pal1Header header{};
    header.magic      = kMxfp4Pal1Magic;
    header.blocks     = blocks;
    header.palette[0] = p0;
    header.palette[1] = p1;

    if (use_raw_scales) {
        header.flags     = kMxfp4Pal1FlagRaw;
        header.b1_bits   = 0;
        header.esc_count = 0;
        std::memcpy(destination, &header, sizeof(header));
        std::uint8_t* scales      = destination + kMxfp4Pal1HeaderBytes;
        const std::uint32_t nib_o = mxfp4_pal1_nibble_offset(blocks, 0, 0, header.flags);
        const std::uint32_t pad   = nib_o - (kMxfp4Pal1HeaderBytes + blocks);
        if (pad) { std::memset(scales + blocks, 0, pad); }
        std::uint8_t* nibbles = destination + nib_o;
        for (std::uint32_t i = 0; i < blocks; ++i) {
            const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
            scales[i]               = src[0];
            std::memcpy(nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes, src + 1,
                        kMxfp4Pal2NibbleBytes);
        }
        const std::uint32_t stored = mxfp4_pal1_stored_bytes(blocks, 0, 0, header.flags);
        return verify_pal1_round_trip(source, raw_bytes, destination, stored) ? stored : 0;
    }

    header.flags     = 0;
    header.b1_bits   = b1_bits;
    header.esc_count = esc_count;
    std::memcpy(destination, &header, sizeof(header));

    const std::uint32_t prefix_off = mxfp4_pal1_prefix_offset();
    const std::uint32_t b0_off     = mxfp4_pal1_b0_offset(blocks);
    const std::uint32_t b1_off     = mxfp4_pal1_b1_offset(blocks);
    const std::uint32_t esc_off    = mxfp4_pal1_escape_offset(blocks, b1_bits);
    const std::uint32_t nib_off    = mxfp4_pal1_nibble_offset(blocks, b1_bits, esc_count, 0u);

    auto* prefix          = reinterpret_cast<Mxfp4Pal1Prefix*>(destination + prefix_off);
    std::uint8_t* b0      = destination + b0_off;
    std::uint8_t* b1      = destination + b1_off;
    std::uint8_t* escapes = destination + esc_off;
    std::uint8_t* nibbles = destination + nib_off;

    std::memset(b0, 0, mxfp4_pal1_b0_bytes(blocks));
    if (const std::uint32_t b1_b = mxfp4_pal1_b1_bytes(b1_bits)) { std::memset(b1, 0, b1_b); }
    if (const std::uint32_t pad = nib_off - (esc_off + esc_count)) {
        std::memset(escapes + esc_count, 0, pad);
    }

    std::uint32_t r1 = 0, r2 = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        if ((i & (kMxfp4Pal1PrefixStride - 1u)) == 0u) {
            prefix[i / kMxfp4Pal1PrefixStride] = {r1, r2};
        }
        const std::uint8_t* src = source + std::size_t(i) * kMxfp4Pal2BlockBytes;
        const std::uint8_t sc   = src[0];
        if (sc != p0) {
            b0[i >> 3] |= static_cast<std::uint8_t>(1u << (i & 7u));
            if (sc != p1) {
                b1[r1 >> 3] |= static_cast<std::uint8_t>(1u << (r1 & 7u));
                escapes[r2++] = sc;
            }
            ++r1;
        }
        std::memcpy(nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes, src + 1,
                    kMxfp4Pal2NibbleBytes);
    }
    if (r1 != b1_bits || r2 != esc_count) { return 0; }
    return verify_pal1_round_trip(source, raw_bytes, destination, normal_stored) ? normal_stored
                                                                                : 0;
}

std::optional<Mxfp4Pal1Header> mxfp4_pal1_header_fast(const std::uint8_t* stored,
                                                      std::uint32_t stored_bytes,
                                                      std::uint32_t raw_bytes) {
    if (!stored || stored_bytes < sizeof(Mxfp4Pal1Header)) { return std::nullopt; }
    Mxfp4Pal1Header header{};
    std::memcpy(&header, stored, sizeof(header));
    if (!check_pal1_geometry(header, stored_bytes, raw_bytes)) { return std::nullopt; }
    return header;
}

std::optional<Mxfp4Pal1Header> mxfp4_pal1_header(const std::uint8_t* stored,
                                                 std::uint32_t stored_bytes,
                                                 std::uint32_t raw_bytes) {
    const auto header = mxfp4_pal1_header_fast(stored, stored_bytes, raw_bytes);
    if (!header) { return std::nullopt; }
    const std::uint32_t blocks = header->blocks;
    if (header->flags & kMxfp4Pal1FlagRaw) {
        const std::uint32_t nib_off = mxfp4_pal1_nibble_offset(blocks, 0, 0, header->flags);
        const std::uint32_t pad     = nib_off - (kMxfp4Pal1HeaderBytes + blocks);
        if (!bytes_all_zero(stored + kMxfp4Pal1HeaderBytes + blocks, pad)) { return std::nullopt; }
        return header;
    }
    const std::uint32_t b0_bytes = mxfp4_pal1_b0_bytes(blocks);
    const std::uint32_t b1_bytes = mxfp4_pal1_b1_bytes(header->b1_bits);
    const std::uint8_t* b0       = stored + mxfp4_pal1_b0_offset(blocks);
    const std::uint8_t* b1       = stored + mxfp4_pal1_b1_offset(blocks);
    const std::uint32_t esc_off  = mxfp4_pal1_escape_offset(blocks, header->b1_bits);
    const std::uint32_t nib_off =
        mxfp4_pal1_nibble_offset(blocks, header->b1_bits, header->esc_count, header->flags);

    if (!trailing_bits_zero(b0, blocks, b0_bytes)) { return std::nullopt; }
    if (!trailing_bits_zero(b1, header->b1_bits, b1_bytes)) { return std::nullopt; }
    if (!bytes_all_zero(stored + esc_off + header->esc_count,
                        nib_off - (esc_off + header->esc_count))) {
        return std::nullopt;
    }
    if (popcount_bytes(b0, b0_bytes) != header->b1_bits) { return std::nullopt; }
    if (popcount_bytes(b1, b1_bytes) != header->esc_count) { return std::nullopt; }

    // Validate every 512-block prefix table entry.
    const std::uint32_t chunks = mxfp4_pal1_prefix_count(blocks);
    const auto* prefix =
        reinterpret_cast<const Mxfp4Pal1Prefix*>(stored + mxfp4_pal1_prefix_offset());
    std::uint32_t r1 = 0, r2 = 0;
    for (std::uint32_t c = 0; c < chunks; ++c) {
        Mxfp4Pal1Prefix entry{};
        std::memcpy(&entry, prefix + c, sizeof(entry));
        if (entry.r1_base != r1 || entry.r2_base != r2) { return std::nullopt; }
        const std::uint32_t chunk_begin = c * kMxfp4Pal1PrefixStride;
        const std::uint32_t chunk_end   = std::min(blocks, chunk_begin + kMxfp4Pal1PrefixStride);
        const std::uint32_t c1          = popcount_bits(b0, chunk_begin, chunk_end);
        const std::uint32_t c2          = popcount_bits(b1, r1, r1 + c1);
        r1 += c1;
        r2 += c2;
    }
    if (r1 != header->b1_bits || r2 != header->esc_count) { return std::nullopt; }
    return header;
}

void mxfp4_pal1_prefix_ranks(const std::uint8_t* stored, const Mxfp4Pal1Header& header,
                             std::uint32_t block_end, std::uint32_t& r1_out,
                             std::uint32_t& r2_out) noexcept {
    if (block_end == 0 || (header.flags & kMxfp4Pal1FlagRaw)) {
        r1_out = 0;
        r2_out = 0;
        return;
    }
    const std::uint32_t clamped = std::min(block_end, header.blocks);
    if (clamped == header.blocks) {
        r1_out = header.b1_bits;
        r2_out = header.esc_count;
        return;
    }
    const std::uint32_t chunk = clamped / kMxfp4Pal1PrefixStride;
    Mxfp4Pal1Prefix entry{};
    std::memcpy(&entry,
                stored + mxfp4_pal1_prefix_offset() +
                    std::size_t(chunk) * sizeof(Mxfp4Pal1Prefix),
                sizeof(entry));
    const std::uint32_t base_block = chunk * kMxfp4Pal1PrefixStride;
    const std::uint8_t* b0         = stored + mxfp4_pal1_b0_offset(header.blocks);
    const std::uint8_t* b1         = stored + mxfp4_pal1_b1_offset(header.blocks);
    const std::uint32_t add_r1     = popcount_bits(b0, base_block, clamped);
    const std::uint32_t add_r2     = popcount_bits(b1, entry.r1_base, entry.r1_base + add_r1);
    r1_out                         = entry.r1_base + add_r1;
    r2_out                         = entry.r2_base + add_r2;
}

bool mxfp4_pal1_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                       std::uint8_t* destination, std::uint32_t raw_bytes) {
    if (!destination) { return false; }
    const auto header = mxfp4_pal1_header(stored, stored_bytes, raw_bytes);
    if (!header) { return false; }
    const std::uint32_t blocks = header->blocks;
    const std::uint8_t* nibbles =
        stored + mxfp4_pal1_nibble_offset(blocks, header->b1_bits, header->esc_count, header->flags);
    if (header->flags & kMxfp4Pal1FlagRaw) {
        const std::uint8_t* scales = stored + kMxfp4Pal1HeaderBytes;
        for (std::uint32_t i = 0; i < blocks; ++i) {
            std::uint8_t* dst = destination + std::size_t(i) * kMxfp4Pal2BlockBytes;
            dst[0]            = scales[i];
            std::memcpy(dst + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                        kMxfp4Pal2NibbleBytes);
        }
        return true;
    }
    const std::uint8_t* b0      = stored + mxfp4_pal1_b0_offset(blocks);
    const std::uint8_t* b1      = stored + mxfp4_pal1_b1_offset(blocks);
    const std::uint8_t* escapes = stored + mxfp4_pal1_escape_offset(blocks, header->b1_bits);
    std::uint32_t r1 = 0, r2 = 0;
    for (std::uint32_t i = 0; i < blocks; ++i) {
        std::uint8_t* dst  = destination + std::size_t(i) * kMxfp4Pal2BlockBytes;
        std::uint8_t scale = header->palette[0];
        if (((b0[i >> 3] >> (i & 7u)) & 1u) != 0u) {
            const bool is_esc = ((b1[r1 >> 3] >> (r1 & 7u)) & 1u) != 0u;
            ++r1;
            scale = is_esc ? escapes[r2++] : header->palette[1];
        }
        dst[0] = scale;
        std::memcpy(dst + 1, nibbles + std::size_t(i) * kMxfp4Pal2NibbleBytes,
                    kMxfp4Pal2NibbleBytes);
    }
    return r1 == header->b1_bits && r2 == header->esc_count;
}

} // namespace ninfer
