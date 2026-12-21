#pragma once

// NMR1 / NMR2: frozen scale-conditioned rANS wire formats for GGUF MXFP4 expert blobs.
//   NMR1 (Wave 1/2): magic "NMR1" (0x31524d4e), 788 B header, S <= 24 segments of 4,096 blocks.
//   NMR2 (Triage 1): magic "NMR2" (0x32524d4e), 1,460 B header, S <= 192 segments of 512 blocks.
// A blob is 98,304 GGUF blocks of 17 bytes (one E8M0 scale byte, then 16 packed bytes holding
// 32 E2M1 nibbles, +0.0 and -0.0 distinct). Both codecs are 100% lossless with a raw fallback
// (stored bytes == source bytes) whenever compression would not shrink the blob. Every lane
// must terminate at kMxfp4RansLower (65,536) with the stream exactly exhausted.

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer {

inline constexpr std::uint32_t kMxfp4RansMagic     = 0x31524d4e; // "NMR1"
inline constexpr std::uint32_t kMxfp4RansV2Magic   = 0x32524d4e; // "NMR2"
inline constexpr std::uint32_t kMxfp4BlockBytes    = 17;
inline constexpr std::uint32_t kMxfp4Restart       = 4096; // blocks per NMR1 segment
inline constexpr std::uint32_t kMxfp4MaxSegments   = 24;
inline constexpr std::uint32_t kMxfp4RestartV2     = 512;  // blocks per NMR2 segment
inline constexpr std::uint32_t kMxfp4MaxSegmentsV2 = 192;
inline constexpr std::uint32_t kMxfp4Lanes         = 32;
inline constexpr std::uint32_t kMxfp4RansLower     = 65536;
inline constexpr std::size_t kMxfp4SegmentBytes    = kMxfp4Restart * kMxfp4BlockBytes;
inline constexpr std::size_t kMxfp4SegmentBytesV2  = kMxfp4RestartV2 * kMxfp4BlockBytes;

struct Mxfp4RansHeader {
    std::uint32_t magic, size, blocks, restart;
    std::uint16_t scales[256], code[5][16];
    std::uint32_t offsets[kMxfp4MaxSegments + 1];
};
static_assert(sizeof(Mxfp4RansHeader) == 788);

struct Mxfp4RansV2Header {
    std::uint32_t magic, size, blocks, restart;
    std::uint16_t scales[256], code[5][16];
    std::uint32_t offsets[kMxfp4MaxSegmentsV2 + 1];
};
static_assert(sizeof(Mxfp4RansV2Header) == 1460);

#if defined(__CUDACC__)
#    define NINFER_MXFP4_HD __host__ __device__
#else
#    define NINFER_MXFP4_HD
#endif
[[nodiscard]] NINFER_MXFP4_HD constexpr int mxfp4_context(int exponent) noexcept {
    return exponent <= 118 ? 0 : exponent >= 122 ? 4 : exponent - 118;
}

// NMR1 API (S <= 24, restart = 4,096 blocks).
[[nodiscard]] bool mxfp4_rans_codable(std::uint64_t raw_bytes) noexcept;
[[nodiscard]] std::uint32_t mxfp4_rans_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                              std::uint8_t* destination);
[[nodiscard]] std::optional<Mxfp4RansHeader> mxfp4_rans_header(const std::uint8_t* stored,
                                                               std::uint32_t stored_bytes);
[[nodiscard]] bool mxfp4_rans_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                     std::uint8_t* destination, std::uint32_t raw_bytes);

// NMR2 API (S <= 192, restart = 512 blocks, 1,460 B header, 193 x u32 offsets).
[[nodiscard]] bool mxfp4_rans_v2_codable(std::uint64_t raw_bytes) noexcept;
[[nodiscard]] std::uint32_t mxfp4_rans_v2_encode(const std::uint8_t* source,
                                                 std::uint32_t raw_bytes,
                                                 std::uint8_t* destination);
[[nodiscard]] std::optional<Mxfp4RansV2Header> mxfp4_rans_v2_header(const std::uint8_t* stored,
                                                                    std::uint32_t stored_bytes);
[[nodiscard]] bool mxfp4_rans_v2_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                        std::uint8_t* destination, std::uint32_t raw_bytes);

// Auto-dispatches NMR1 or NMR2 by magic (raw fallback copies verbatim when stored == raw).
[[nodiscard]] bool mxfp4_rans_any_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                                         std::uint8_t* destination, std::uint32_t raw_bytes);

class Mxfp4RansTables {
public:
    [[nodiscard]] bool build(const Mxfp4RansHeader& header);
    [[nodiscard]] bool build(const Mxfp4RansV2Header& header);

    [[nodiscard]] bool decode_segment(const std::uint8_t* stored, const Mxfp4RansHeader& header,
                                      std::uint32_t segment, std::uint8_t* destination) const;
    [[nodiscard]] bool decode_segment(const std::uint8_t* stored, const Mxfp4RansV2Header& header,
                                      std::uint32_t segment, std::uint8_t* destination) const;

private:
    [[nodiscard]] bool build_cdfs(const std::uint16_t (&scales)[256],
                                  const std::uint16_t (&code)[5][16]);
    [[nodiscard]] bool decode_range(const std::uint8_t* stored, std::uint32_t start,
                                    std::uint32_t stop, std::uint32_t restart,
                                    std::uint8_t* destination) const;

    struct Table {
        std::uint8_t index[4096];
        std::uint16_t start[256], freq[256];
    };
    Table scales_{}, values_[5]{};
};

} // namespace ninfer
