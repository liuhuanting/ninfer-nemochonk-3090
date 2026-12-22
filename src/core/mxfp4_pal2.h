#pragma once

// PAL2-bitmap and PAL1-2level: lossless E8M0 scale-palette containers for GGUF MXFP4 expert blobs.
// E2M1 nibbles remain completely raw (+0.0 / -0.0 verbatim) and E8M0 scale bytes are exact,
// so decode(encode(x)) == x byte-for-byte with zero staging buffer needed on CPU or GPU.
//
// PAL2-bitmap ("PLT2") per-blob wire layout (little endian, no padding):
//   [0, 16)                                  16 B header:
//                                              u32 magic = 0x32544C50 ("PLT2")
//                                              u32 esc_count
//                                              u8  palette[4]
//                                              u8  flags (bit0 = raw-scales fallback)
//                                              u8  reserved[3] = {0, 0, 0}
//   Normal mode (flags & 1 == 0):
//     [16, 16 + idx_bytes)                   packed 2-bit palette indices (block i at byte
//                                              i >> 2, bits 2 * (i & 3); ignored on escapes)
//     [16 + idx_bytes, 16 + idx + bm)        escape bitmap (bit i = block i is an escape;
//                                              escape rank = popcount of preceding bits)
//     [16 + idx + bm, 16 + idx + bm + esc)   esc_count raw E8M0 escape scales in block order
//     [16 + idx + bm + esc, stored_bytes)    blocks * 16 raw E2M1 nibble bytes
//     For 98,304 blocks: idx=24,576, bm=12,288, nibbles start at 36,880 + esc_count.
//   Raw-scales fallback (flags & 1 != 0; used when idx + bm + esc >= blocks - 16,
//     i.e. >= 98,288 B for 98,304 blocks):
//     [16, 16 + blocks)                      raw E8M0 scale bytes
//     [16 + blocks, 16 + blocks * 17)        raw E2M1 nibble bytes
//
// PAL1-2level ("PLT1") per-blob wire layout (little endian, 16 B aligned nibbles):
//   [0, 32)                                  32 B header:
//                                              u32 magic = 0x31544C50 ("PLT1")
//                                              u32 blocks (multiple of 8, <= 0x0FFFFFFF)
//                                              u32 b1_bits (popcount(B0) <= blocks)
//                                              u32 esc_count (popcount(B1) <= b1_bits)
//                                              u8  palette[2] (top-2 E8M0 scales)
//                                              u8  flags (bit0 = raw-scales fallback)
//                                              u8  reserved[13] = {0}
//   Normal mode (flags & 1 == 0):
//     [32, 32 + prefix_bytes)                prefix table: ceil(blocks/512) entries of
//                                              {u32 r1_base, u32 r2_base} (8 B each)
//     [prefix_end, b0_end)                   B0 bitmap (ceil(blocks/32)*4 B, trailing bits 0):
//                                              0 -> palette[0], 1 -> rank r1 into B1
//     [b0_end, b1_end)                       B1 bitmap (ceil(b1_bits/32)*4 B, trailing bits 0):
//                                              0 -> palette[1], 1 -> rank r2 into esc[]
//     [b1_end, b1_end + esc_count)           esc_count raw E8M0 escape scales
//     [b1_end + esc_count, nib_off)          0..15 zero padding bytes to 16 B boundary
//     [nib_off, stored_bytes)                blocks * 16 raw E2M1 nibble bytes (+0.0/-0.0 exact)
//   Raw-scales fallback (flags & 1 != 0; used when normal stored_bytes >= raw_bytes):
//     [32, 32 + blocks)                      raw E8M0 scale bytes
//     [32 + blocks, nib_off)                 0..15 zero padding bytes to 16 B boundary
//     [nib_off, stored_bytes)                blocks * 16 raw E2M1 nibble bytes

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer {

#if defined(__CUDACC__)
#    define NINFER_PAL2_HD __host__ __device__
#else
#    define NINFER_PAL2_HD
#endif

inline constexpr std::uint32_t kMxfp4Pal2Magic       = 0x32544C50u; // "PLT2"
inline constexpr std::uint32_t kMxfp4Pal2FlagRaw     = 1u;
inline constexpr std::uint32_t kMxfp4Pal2BlockBytes  = 17u;
inline constexpr std::uint32_t kMxfp4Pal2NibbleBytes = 16u;
inline constexpr std::uint32_t kMxfp4Pal2HeaderBytes = 16u;
inline constexpr std::uint32_t kMxfp4Pal2ArenaAlign  = 256u;

inline constexpr std::uint32_t kMxfp4Pal1Magic        = 0x31544C50u; // "PLT1"
inline constexpr std::uint32_t kMxfp4Pal1FlagRaw      = 1u;
inline constexpr std::uint32_t kMxfp4Pal1HeaderBytes  = 32u;
inline constexpr std::uint32_t kMxfp4Pal1PrefixStride = 512u; // 16 u32 words of B0

struct Mxfp4Pal2Header {
    std::uint32_t magic;
    std::uint32_t esc_count;
    std::uint8_t palette[4];
    std::uint8_t flags;
    std::uint8_t reserved[3];
};
static_assert(sizeof(Mxfp4Pal2Header) == 16);

struct Mxfp4Pal1Header {
    std::uint32_t magic;
    std::uint32_t blocks;
    std::uint32_t b1_bits;
    std::uint32_t esc_count;
    std::uint8_t palette[2];
    std::uint8_t flags;
    std::uint8_t reserved[13];
};
static_assert(sizeof(Mxfp4Pal1Header) == 32);

struct Mxfp4Pal1Prefix {
    std::uint32_t r1_base;
    std::uint32_t r2_base;
};
static_assert(sizeof(Mxfp4Pal1Prefix) == 8);

struct Mxfp4Pal2DirEntry {
    std::uint64_t offset   = 0;
    std::uint32_t length   = 0;
    std::uint32_t raw_flag = 0;
};
static_assert(sizeof(Mxfp4Pal2DirEntry) == 16);

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_index_bytes(
    std::uint32_t blocks) noexcept {
    return (blocks + 3u) / 4u;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_bitmap_bytes(
    std::uint32_t blocks) noexcept {
    return (blocks + 7u) / 8u;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_index_offset() noexcept {
    return kMxfp4Pal2HeaderBytes;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_bitmap_offset(
    std::uint32_t blocks) noexcept {
    return kMxfp4Pal2HeaderBytes + mxfp4_pal2_index_bytes(blocks);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_escape_offset(
    std::uint32_t blocks) noexcept {
    return mxfp4_pal2_bitmap_offset(blocks) + mxfp4_pal2_bitmap_bytes(blocks);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_nibble_offset(
    std::uint32_t blocks, std::uint32_t esc_count, std::uint8_t flags) noexcept {
    return (flags & kMxfp4Pal2FlagRaw)
               ? (kMxfp4Pal2HeaderBytes + blocks)
               : (mxfp4_pal2_escape_offset(blocks) + esc_count);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_stored_bytes(
    std::uint32_t blocks, std::uint32_t esc_count, std::uint8_t flags) noexcept {
    return mxfp4_pal2_nibble_offset(blocks, esc_count, flags) + blocks * kMxfp4Pal2NibbleBytes;
}

// Recovers exact block count from a validated PAL2 header + stored size (0 if inconsistent).
[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal2_blocks_from_stored(
    const Mxfp4Pal2Header& header, std::uint32_t stored_bytes) noexcept {
    if (header.magic != kMxfp4Pal2Magic || (header.flags & ~kMxfp4Pal2FlagRaw) != 0) { return 0; }
    if (header.reserved[0] || header.reserved[1] || header.reserved[2]) { return 0; }
    if (header.flags & kMxfp4Pal2FlagRaw) {
        if (header.esc_count != 0 || stored_bytes <= kMxfp4Pal2HeaderBytes) { return 0; }
        const std::uint32_t body = stored_bytes - kMxfp4Pal2HeaderBytes;
        if (body % kMxfp4Pal2BlockBytes != 0) { return 0; }
        const std::uint32_t blocks = body / kMxfp4Pal2BlockBytes;
        return (blocks != 0 && (blocks % 8u) == 0) ? blocks : 0;
    }
    if (stored_bytes <= kMxfp4Pal2HeaderBytes + header.esc_count) { return 0; }
    const std::uint32_t body = stored_bytes - kMxfp4Pal2HeaderBytes - header.esc_count;
    if (body % 131u != 0) { return 0; }
    const std::uint32_t blocks = (body / 131u) * 8u;
    return (blocks != 0 && header.esc_count <= blocks) ? blocks : 0;
}

[[nodiscard]] NINFER_PAL2_HD constexpr bool mxfp4_pal2_codable(std::uint64_t raw_bytes) noexcept {
    return raw_bytes != 0 && raw_bytes % kMxfp4Pal2BlockBytes == 0 &&
           (raw_bytes / kMxfp4Pal2BlockBytes) % 8u == 0 &&
           (raw_bytes / kMxfp4Pal2BlockBytes) <= 0x0FFFFFFFu;
}

// Capacity required for mxfp4_pal2_encode output (handles raw-scales fallback header).
[[nodiscard]] constexpr std::uint32_t mxfp4_pal2_max_bytes(std::uint32_t raw_bytes) noexcept {
    return raw_bytes + kMxfp4Pal2HeaderBytes;
}

// ---- PAL1-2level layout helpers ----------------------------------------------------------------

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_align16(
    std::uint32_t bytes) noexcept {
    return (bytes + 15u) & ~15u;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_prefix_count(
    std::uint32_t blocks) noexcept {
    return (blocks + kMxfp4Pal1PrefixStride - 1u) / kMxfp4Pal1PrefixStride;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_prefix_bytes(
    std::uint32_t blocks) noexcept {
    return mxfp4_pal1_prefix_count(blocks) * std::uint32_t(sizeof(Mxfp4Pal1Prefix));
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_b0_bytes(
    std::uint32_t blocks) noexcept {
    return ((blocks + 31u) / 32u) * 4u;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_b1_bytes(
    std::uint32_t b1_bits) noexcept {
    return ((b1_bits + 31u) / 32u) * 4u;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_prefix_offset() noexcept {
    return kMxfp4Pal1HeaderBytes;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_b0_offset(
    std::uint32_t blocks) noexcept {
    return kMxfp4Pal1HeaderBytes + mxfp4_pal1_prefix_bytes(blocks);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_b1_offset(
    std::uint32_t blocks) noexcept {
    return mxfp4_pal1_b0_offset(blocks) + mxfp4_pal1_b0_bytes(blocks);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_escape_offset(
    std::uint32_t blocks, std::uint32_t b1_bits) noexcept {
    return mxfp4_pal1_b1_offset(blocks) + mxfp4_pal1_b1_bytes(b1_bits);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_nibble_offset(
    std::uint32_t blocks, std::uint32_t b1_bits, std::uint32_t esc_count,
    std::uint8_t flags) noexcept {
    return (flags & kMxfp4Pal1FlagRaw)
               ? mxfp4_pal1_align16(kMxfp4Pal1HeaderBytes + blocks)
               : mxfp4_pal1_align16(mxfp4_pal1_escape_offset(blocks, b1_bits) + esc_count);
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_stored_bytes(
    std::uint32_t blocks, std::uint32_t b1_bits, std::uint32_t esc_count,
    std::uint8_t flags) noexcept {
    return mxfp4_pal1_nibble_offset(blocks, b1_bits, esc_count, flags) +
           blocks * kMxfp4Pal2NibbleBytes;
}

[[nodiscard]] NINFER_PAL2_HD constexpr std::uint32_t mxfp4_pal1_blocks_from_stored(
    const Mxfp4Pal1Header& header, std::uint32_t stored_bytes) noexcept {
    if (header.magic != kMxfp4Pal1Magic || (header.flags & ~kMxfp4Pal1FlagRaw) != 0) { return 0; }
    for (int i = 0; i < 13; ++i) {
        if (header.reserved[i] != 0) { return 0; }
    }
    if (header.blocks == 0 || (header.blocks % 8u) != 0 || header.blocks > 0x0FFFFFFFu) {
        return 0;
    }
    if (header.flags & kMxfp4Pal1FlagRaw) {
        if (header.b1_bits != 0 || header.esc_count != 0) { return 0; }
        return stored_bytes == mxfp4_pal1_stored_bytes(header.blocks, 0, 0, header.flags)
                   ? header.blocks
                   : 0;
    }
    if (header.b1_bits > header.blocks || header.esc_count > header.b1_bits) { return 0; }
    return stored_bytes == mxfp4_pal1_stored_bytes(header.blocks, header.b1_bits, header.esc_count,
                                                   header.flags)
               ? header.blocks
               : 0;
}

[[nodiscard]] NINFER_PAL2_HD constexpr bool mxfp4_pal1_codable(std::uint64_t raw_bytes) noexcept {
    return mxfp4_pal2_codable(raw_bytes);
}

// Capacity required for mxfp4_pal1_encode output (handles raw-scales fallback + 16 B alignment).
[[nodiscard]] constexpr std::uint32_t mxfp4_pal1_max_bytes(std::uint32_t raw_bytes) noexcept {
    return raw_bytes + kMxfp4Pal1HeaderBytes + 16u;
}

// ---- PAL2-bitmap host API ----------------------------------------------------------------------

[[nodiscard]] std::uint32_t mxfp4_pal2_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                              std::uint8_t* destination,
                                              bool force_raw_scales = false);

[[nodiscard]] std::optional<Mxfp4Pal2Header> mxfp4_pal2_header(const std::uint8_t* stored,
                                                               std::uint32_t stored_bytes,
                                                               std::uint32_t raw_bytes);

[[nodiscard]] std::optional<Mxfp4Pal2Header> mxfp4_pal2_header_fast(const std::uint8_t* stored,
                                                                    std::uint32_t stored_bytes,
                                                                    std::uint32_t raw_bytes);

[[nodiscard]] bool mxfp4_pal2_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                     std::uint8_t* destination, std::uint32_t raw_bytes);

[[nodiscard]] std::uint32_t mxfp4_pal2_prefix_escapes(const std::uint8_t* bitmap,
                                                      std::uint32_t block_end) noexcept;

// ---- PAL1-2level host API ----------------------------------------------------------------------

// Encodes `source` (`raw_bytes`) into `destination` (capacity >= mxfp4_pal1_max_bytes(raw_bytes),
// non-aliasing). Selects the 2 most frequent E8M0 exponents (ties broken by ascending exponent).
// Sets flags bit0 (raw-scales fallback) when compressed size >= raw_bytes or `force_raw_scales`.
// Verifies memcmp == 0 round-trip before returning; returns 0 on uncodable input or verification failure.
[[nodiscard]] std::uint32_t mxfp4_pal1_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                              std::uint8_t* destination,
                                              bool force_raw_scales = false);

// Full structural + bitmap popcount + prefix table + padding validation.
[[nodiscard]] std::optional<Mxfp4Pal1Header> mxfp4_pal1_header(const std::uint8_t* stored,
                                                               std::uint32_t stored_bytes,
                                                               std::uint32_t raw_bytes);

// Fast header-only geometry check (for already-validated host blobs).
[[nodiscard]] std::optional<Mxfp4Pal1Header> mxfp4_pal1_header_fast(const std::uint8_t* stored,
                                                                    std::uint32_t stored_bytes,
                                                                    std::uint32_t raw_bytes);

// Exact inverse of mxfp4_pal1_encode. Validates all invariants before writing.
[[nodiscard]] bool mxfp4_pal1_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                     std::uint8_t* destination, std::uint32_t raw_bytes);

// Exact (r1, r2) ranks preceding `block_end` in a validated PAL1-2level blob using O(1) prefix lookup.
void mxfp4_pal1_prefix_ranks(const std::uint8_t* stored, const Mxfp4Pal1Header& header,
                             std::uint32_t block_end, std::uint32_t& r1_out,
                             std::uint32_t& r2_out) noexcept;

} // namespace ninfer
