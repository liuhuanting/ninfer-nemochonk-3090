#pragma once

// NMR1: the frozen scale-conditioned rANS wire format for GGUF MXFP4 expert blobs, promoted
// unchanged from the Wave 1 census tool (tools/mxfp4_rans_census.cpp), which verified all
// 28,672 blobs of both NemoChonk artifacts bit for bit. A blob is 98,304 GGUF blocks of 17
// bytes (one E8M0 scale byte, then 16 packed bytes holding 32 E2M1 nibbles, +0.0 and -0.0
// distinct). The codec is exact: decode(encode(x)) == x for every input, with a raw fallback
// (the stored bytes are the source bytes) whenever compression would not shrink the blob.
//
// Wire layout (little endian, no padding): a 788-byte header, then 24 restart segments of
// 4,096 blocks each. The header carries the 12-bit normalized CDF ends of the 256-symbol
// scale alphabet and of five 16-symbol nibble alphabets, one per E8M0 exponent context
// (<=118, 119, 120, 121, >=122), and the byte offset of every segment. A segment is 32
// little-endian rANS states followed by interleaved 16-bit renormalizations: decode reads
// the segment's scales first (128 groups of 32 consecutive scales, lane = index % 32), then
// its blocks (lanes 0..15 the low nibbles in byte order, lanes 16..31 the high nibbles),
// consuming renormalization words in ascending lane order. Every lane must end back at the
// lower bound with the stream exactly exhausted, so corruption is loud, never silent.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace ninfer {

inline constexpr std::uint32_t kMxfp4RansMagic   = 0x31524d4e; // "NMR1"
inline constexpr std::uint32_t kMxfp4BlockBytes  = 17;
inline constexpr std::uint32_t kMxfp4Restart     = 4096; // blocks a restart segment
inline constexpr std::uint32_t kMxfp4MaxSegments = 24;
inline constexpr std::uint32_t kMxfp4Lanes       = 32;
inline constexpr std::uint32_t kMxfp4RansLower   = 65536;
inline constexpr std::size_t kMxfp4SegmentBytes  = kMxfp4Restart * kMxfp4BlockBytes;

struct Mxfp4RansHeader {
    std::uint32_t magic, size, blocks, restart;
    std::uint16_t scales[256], code[5][16];
    std::uint32_t offsets[kMxfp4MaxSegments + 1];
};
static_assert(sizeof(Mxfp4RansHeader) == 788);

// The exponent context of an E8M0 scale byte (shared with the GPU decoder).
#if defined(__CUDACC__)
#    define NINFER_MXFP4_HD __host__ __device__
#else
#    define NINFER_MXFP4_HD
#endif
[[nodiscard]] NINFER_MXFP4_HD constexpr int mxfp4_context(int exponent) noexcept {
    return exponent <= 118 ? 0 : exponent >= 122 ? 4 : exponent - 118;
}

// Whether `raw_bytes` is a blob the codec codes (whole restart segments, at most the frozen
// segment count). Anything else is stored raw by mxfp4_rans_encode.
[[nodiscard]] bool mxfp4_rans_codable(std::uint64_t raw_bytes) noexcept;

// Codes `source` (raw_bytes) into `destination` (capacity at least raw_bytes, not aliasing
// the source) and returns the stored byte count: raw_bytes itself when the raw fallback was
// taken (the destination then holds an exact copy of the source), else a smaller NMR1 blob.
[[nodiscard]] std::uint32_t mxfp4_rans_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                              std::uint8_t* destination);

// The header of a stored blob, when it is NMR1 at all: magic, size and geometry checked
// against `stored_bytes` and the codable shape. A raw-fallback blob has no header.
[[nodiscard]] std::optional<Mxfp4RansHeader> mxfp4_rans_header(const std::uint8_t* stored,
                                                               std::uint32_t stored_bytes);

// Exact inverse of mxfp4_rans_encode: writes raw_bytes to `destination`. False (with the
// destination's contents unspecified) when the stored bytes are not a well-formed NMR1 blob
// of exactly this raw size. A raw fallback (stored_bytes == raw_bytes, no header) copies.
[[nodiscard]] bool mxfp4_rans_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                     std::uint8_t* destination, std::uint32_t raw_bytes);

// The decode tables of one blob, built once from its header so its restart segments can be
// decoded one at a time (the CPU expert path decodes a segment into thread scratch right
// before the rows that read it, never materializing the whole blob).
class Mxfp4RansTables {
public:
    // False when a CDF is not a normalized 12-bit distribution.
    [[nodiscard]] bool build(const Mxfp4RansHeader& header);

    // Segment `segment` of the blob `stored` (whose header these tables were built from)
    // into `destination` (kMxfp4SegmentBytes). False on a malformed stream.
    [[nodiscard]] bool decode_segment(const std::uint8_t* stored, const Mxfp4RansHeader& header,
                                      std::uint32_t segment, std::uint8_t* destination) const;

private:
    struct Table {
        std::uint8_t index[4096];
        std::uint16_t start[256], freq[256];
    };
    Table scales_{}, values_[5]{};
};

} // namespace ninfer
