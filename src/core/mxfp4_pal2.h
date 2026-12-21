#pragma once

// PAL2-bitmap: lossless 2-bit E8M0 scale-palette container for GGUF MXFP4 expert blobs.
// E2M1 nibbles remain completely raw (+0.0 / -0.0 verbatim) and E8M0 scale bytes are exact,
// so decode(encode(x)) == x byte-for-byte with zero staging buffer needed on CPU or GPU.
//
// Per-blob wire layout (little endian, no padding):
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

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer {

#if defined(__CUDACC__)
#    define NINFER_PAL2_HD __host__ __device__
#else
#    define NINFER_PAL2_HD
#endif

inline constexpr std::uint32_t kMxfp4Pal2Magic     = 0x32544C50u; // "PLT2"
inline constexpr std::uint32_t kMxfp4Pal2FlagRaw   = 1u;
inline constexpr std::uint32_t kMxfp4Pal2BlockBytes = 17u;
inline constexpr std::uint32_t kMxfp4Pal2NibbleBytes = 16u;
inline constexpr std::uint32_t kMxfp4Pal2HeaderBytes = 16u;
inline constexpr std::uint32_t kMxfp4Pal2ArenaAlign = 256u;

struct Mxfp4Pal2Header {
    std::uint32_t magic;
    std::uint32_t esc_count;
    std::uint8_t palette[4];
    std::uint8_t flags;
    std::uint8_t reserved[3];
};
static_assert(sizeof(Mxfp4Pal2Header) == 16);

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

// Encodes `source` (`raw_bytes`) into `destination` (capacity >= raw_bytes + 16, non-aliasing).
// Selects the 4 most frequent E8M0 exponents (ties broken by ascending exponent value).
// Sets flags bit0 (raw-scales fallback) when idx_bytes + bm_bytes + esc_count >= blocks - 16
// (or when `force_raw_scales` is true, for testing). Verifies memcmp == 0 round-trip before
// returning; returns 0 on uncodable input or internal verification failure.
[[nodiscard]] std::uint32_t mxfp4_pal2_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                              std::uint8_t* destination,
                                              bool force_raw_scales = false);

// Parses and validates header + size + bitmap popcount invariants against `stored_bytes`
// and `raw_bytes`. Returns nullopt on any malformed or mismatched input.
[[nodiscard]] std::optional<Mxfp4Pal2Header> mxfp4_pal2_header(const std::uint8_t* stored,
                                                               std::uint32_t stored_bytes,
                                                               std::uint32_t raw_bytes);

// Header-only structural check (does not scan bitmap popcount; for fast inner dispatch on
// already-validated host blobs when raw_bytes is known).
[[nodiscard]] std::optional<Mxfp4Pal2Header> mxfp4_pal2_header_fast(const std::uint8_t* stored,
                                                                    std::uint32_t stored_bytes,
                                                                    std::uint32_t raw_bytes);

// Exact inverse of mxfp4_pal2_encode. Validates all invariants (magic, flags, reserved,
// esc_count <= blocks, exact stored size, popcount(bitmap) == esc_count).
[[nodiscard]] bool mxfp4_pal2_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                     std::uint8_t* destination, std::uint32_t raw_bytes);

// Exact scale byte of block `block_index` from a validated PAL2 buffer, given precomputed
// escape count preceding `block_index` (or use `mxfp4_pal2_prefix_escapes` once per row).
[[nodiscard]] std::uint32_t mxfp4_pal2_prefix_escapes(const std::uint8_t* bitmap,
                                                      std::uint32_t block_end) noexcept;

} // namespace ninfer
