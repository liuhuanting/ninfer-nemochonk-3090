#include "core/mxfp4_rans.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <vector>

namespace ninfer {
namespace {

using U = std::uint32_t;
using H = std::uint16_t;
using B = std::uint8_t;

static_assert(std::endian::native == std::endian::little);

U symbol_of(const B* block, U lane) {
    return (block[1 + lane % 16] >> (lane >= 16 ? 4 : 0)) & 15;
}

template <int N>
void normalize(const U (&hist)[N], H (&cdf)[N]) {
    U total = 0, used = 0;
    for (U h : hist) {
        total += h;
        used += h != 0;
    }
    U sum = 0, seen = 0;
    for (int i = 0; i < N; ++i) {
        sum += hist[i];
        seen += hist[i] != 0;
        cdf[i] = total ? H(seen + std::uint64_t(sum) * (4096 - used) / total) : 4096;
    }
}

struct Encoder {
    U x[kMxfp4Lanes];
    H* ptr;
    void put(U lane, U s, const H* end) {
        const U lo = s ? end[s - 1] : 0, f = end[s] - lo;
        U a = x[lane];
        if ((a >> 20) >= f) {
            *--ptr = H(a);
            a >>= 16;
        }
        x[lane] = (a / f << 12) + a % f + lo;
    }
};

struct Decoder {
    U x[kMxfp4Lanes];
    const H* ptr;
    const H* stop;
    bool ok = true;
    template <class Table>
    U get(U lane, const Table& t) {
        U a = x[lane], slot = a & 4095, s = t.index[slot];
        a = (a >> 12) * t.freq[s] + slot - t.start[s];
        if (a < kMxfp4RansLower) {
            if (ptr == stop) {
                ok = false;
                return s;
            }
            a = (a << 16) | *ptr++;
        }
        x[lane] = a;
        return s;
    }
};

template <class Header, U Magic, U Restart, U MaxSegments>
std::uint32_t encode_impl(const B* source, U raw_bytes, B* destination) {
    const std::size_t seg_bytes = std::size_t(Restart) * kMxfp4BlockBytes;
    if (raw_bytes == 0 || raw_bytes % seg_bytes != 0 || raw_bytes / seg_bytes > MaxSegments) {
        std::memcpy(destination, source, raw_bytes);
        return raw_bytes;
    }
    const U blocks = raw_bytes / kMxfp4BlockBytes;
    const U nseg   = blocks / Restart;
    U scales[256]{}, codes[5][16]{};
    for (U i = 0; i < blocks; ++i) {
        const B* p = source + std::size_t(i) * kMxfp4BlockBytes;
        ++scales[*p];
        auto& h = codes[mxfp4_context(*p)];
        for (U j = 1; j <= 16; ++j) {
            ++h[p[j] & 15];
            ++h[p[j] >> 4];
        }
    }
    Header header{};
    header.magic   = Magic;
    header.blocks  = blocks;
    header.restart = Restart;
    normalize(scales, header.scales);
    for (int i = 0; i < 5; ++i) normalize(codes[i], header.code[i]);
    U pos = sizeof(header);
    std::vector<H> stack(static_cast<std::size_t>(Restart) * 33);
    for (U g = 0; g < nseg; ++g) {
        header.offsets[g] = pos;
        Encoder e{};
        std::fill_n(e.x, kMxfp4Lanes, kMxfp4RansLower);
        e.ptr         = stack.data() + stack.size();
        const B* base = source + std::size_t(g) * seg_bytes;
        for (U i = Restart; i--;) {
            const B* p      = base + std::size_t(i) * kMxfp4BlockBytes;
            const auto* cdf = header.code[mxfp4_context(*p)];
            for (U j = kMxfp4Lanes; j--;) e.put(j, symbol_of(p, j), cdf);
        }
        for (U i = Restart; i--;) {
            e.put(i % kMxfp4Lanes, base[std::size_t(i) * kMxfp4BlockBytes], header.scales);
        }
        const U size = U(stack.data() + stack.size() - e.ptr) * 2;
        if (pos + sizeof(e.x) + size >= raw_bytes) {
            std::memcpy(destination, source, raw_bytes);
            return raw_bytes;
        }
        std::memcpy(destination + pos, e.x, sizeof(e.x));
        pos += sizeof(e.x);
        std::memcpy(destination + pos, e.ptr, size);
        pos += size;
    }
    header.size = header.offsets[nseg] = pos;
    std::memcpy(destination, &header, sizeof(header));
    return pos;
}

template <class Header, U Magic, U Restart, U MaxSegments>
std::optional<Header> header_impl(const B* stored, U stored_bytes) {
    if (!stored || stored_bytes < sizeof(Header)) { return std::nullopt; }
    Header header;
    std::memcpy(&header, stored, sizeof(header));
    if (header.magic != Magic || header.size != stored_bytes || header.restart != Restart ||
        header.blocks == 0 || header.blocks % Restart != 0) {
        return std::nullopt;
    }
    const U nseg = header.blocks / Restart;
    if (nseg > MaxSegments || header.offsets[0] != sizeof(header) ||
        header.offsets[nseg] != stored_bytes) {
        return std::nullopt;
    }
    for (U g = 0; g < nseg; ++g) {
        if (header.offsets[g + 1] < header.offsets[g] + sizeof(U) * kMxfp4Lanes ||
            ((header.offsets[g + 1] - header.offsets[g]) & 1) != 0) {
            return std::nullopt;
        }
    }
    return header;
}

} // namespace

bool mxfp4_rans_codable(std::uint64_t raw_bytes) noexcept {
    if (raw_bytes == 0 || raw_bytes % kMxfp4SegmentBytes != 0) { return false; }
    return raw_bytes / kMxfp4SegmentBytes <= kMxfp4MaxSegments;
}

bool mxfp4_rans_v2_codable(std::uint64_t raw_bytes) noexcept {
    if (raw_bytes == 0 || raw_bytes % kMxfp4SegmentBytesV2 != 0) { return false; }
    return raw_bytes / kMxfp4SegmentBytesV2 <= kMxfp4MaxSegmentsV2;
}

std::uint32_t mxfp4_rans_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                std::uint8_t* destination) {
    return encode_impl<Mxfp4RansHeader, kMxfp4RansMagic, kMxfp4Restart, kMxfp4MaxSegments>(
        source, raw_bytes, destination);
}

std::uint32_t mxfp4_rans_v2_encode(const std::uint8_t* source, std::uint32_t raw_bytes,
                                   std::uint8_t* destination) {
    return encode_impl<Mxfp4RansV2Header, kMxfp4RansV2Magic, kMxfp4RestartV2, kMxfp4MaxSegmentsV2>(
        source, raw_bytes, destination);
}

std::optional<Mxfp4RansHeader> mxfp4_rans_header(const std::uint8_t* stored,
                                                 std::uint32_t stored_bytes) {
    return header_impl<Mxfp4RansHeader, kMxfp4RansMagic, kMxfp4Restart, kMxfp4MaxSegments>(
        stored, stored_bytes);
}

std::optional<Mxfp4RansV2Header> mxfp4_rans_v2_header(const std::uint8_t* stored,
                                                      std::uint32_t stored_bytes) {
    return header_impl<Mxfp4RansV2Header, kMxfp4RansV2Magic, kMxfp4RestartV2, kMxfp4MaxSegmentsV2>(
        stored, stored_bytes);
}

bool Mxfp4RansTables::build_cdfs(const H (&scales)[256], const H (&code)[5][16]) {
    const auto build_one = [](const H* cdf, int n, Table& table) {
        U prev = 0;
        for (int i = 0; i < n; ++i) {
            if (cdf[i] < prev || cdf[i] > 4096) { return false; }
            std::memset(table.index + prev, i, cdf[i] - prev);
            table.start[i] = H(prev);
            table.freq[i]  = H(cdf[i] - prev);
            prev           = cdf[i];
        }
        return prev == 4096;
    };
    if (!build_one(scales, 256, scales_)) { return false; }
    for (int i = 0; i < 5; ++i) {
        if (!build_one(code[i], 16, values_[i])) { return false; }
    }
    return true;
}

bool Mxfp4RansTables::build(const Mxfp4RansHeader& header) {
    return build_cdfs(header.scales, header.code);
}

bool Mxfp4RansTables::build(const Mxfp4RansV2Header& header) {
    return build_cdfs(header.scales, header.code);
}

bool Mxfp4RansTables::decode_range(const B* stored, U start, U stop, U restart,
                                   B* destination) const {
    Decoder d{};
    std::memcpy(d.x, stored + start, sizeof(d.x));
    d.ptr   = reinterpret_cast<const H*>(stored + start + sizeof(d.x));
    d.stop  = reinterpret_cast<const H*>(stored + stop);
    B* base = destination;
    for (U i = 0; i < restart; ++i) {
        base[std::size_t(kMxfp4BlockBytes) * i] = B(d.get(i % kMxfp4Lanes, scales_));
    }
    for (U i = 0; i < restart; ++i) {
        B* p              = base + std::size_t(kMxfp4BlockBytes) * i;
        const auto& table = values_[mxfp4_context(*p)];
        for (U j = 0; j < 16; ++j) p[1 + j] = B(d.get(j, table));
        for (U j = 0; j < 16; ++j) p[1 + j] |= B(d.get(j + 16, table) << 4);
    }
    if (!d.ok || d.ptr != d.stop) { return false; }
    for (auto a : d.x) {
        if (a != kMxfp4RansLower) { return false; }
    }
    return true;
}

bool Mxfp4RansTables::decode_segment(const B* stored, const Mxfp4RansHeader& header, U segment,
                                     B* destination) const {
    return decode_range(stored, header.offsets[segment], header.offsets[segment + 1],
                        kMxfp4Restart, destination);
}

bool Mxfp4RansTables::decode_segment(const B* stored, const Mxfp4RansV2Header& header, U segment,
                                     B* destination) const {
    return decode_range(stored, header.offsets[segment], header.offsets[segment + 1],
                        kMxfp4RestartV2, destination);
}

bool mxfp4_rans_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                       std::uint8_t* destination, std::uint32_t raw_bytes) {
    if (stored_bytes == raw_bytes) {
        std::memcpy(destination, stored, raw_bytes);
        return true;
    }
    const auto header = mxfp4_rans_header(stored, stored_bytes);
    if (!header || std::uint64_t(header->blocks) * kMxfp4BlockBytes != raw_bytes) { return false; }
    Mxfp4RansTables tables;
    if (!tables.build(*header)) { return false; }
    const U nseg = header->blocks / kMxfp4Restart;
    for (U g = 0; g < nseg; ++g) {
        if (!tables.decode_segment(stored, *header, g,
                                   destination + std::size_t(g) * kMxfp4SegmentBytes)) {
            return false;
        }
    }
    return true;
}

bool mxfp4_rans_v2_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                          std::uint8_t* destination, std::uint32_t raw_bytes) {
    if (stored_bytes == raw_bytes) {
        std::memcpy(destination, stored, raw_bytes);
        return true;
    }
    const auto header = mxfp4_rans_v2_header(stored, stored_bytes);
    if (!header || std::uint64_t(header->blocks) * kMxfp4BlockBytes != raw_bytes) { return false; }
    Mxfp4RansTables tables;
    if (!tables.build(*header)) { return false; }
    const U nseg = header->blocks / kMxfp4RestartV2;
    for (U g = 0; g < nseg; ++g) {
        if (!tables.decode_segment(stored, *header, g,
                                   destination + std::size_t(g) * kMxfp4SegmentBytesV2)) {
            return false;
        }
    }
    return true;
}

bool mxfp4_rans_any_decode(const std::uint8_t* stored, std::uint32_t stored_bytes,
                           std::uint8_t* destination, std::uint32_t raw_bytes) {
    if (stored_bytes == raw_bytes) {
        std::memcpy(destination, stored, raw_bytes);
        return true;
    }
    if (stored_bytes < 4) { return false; }
    std::uint32_t magic = 0;
    std::memcpy(&magic, stored, 4);
    if (magic == kMxfp4RansV2Magic) {
        return mxfp4_rans_v2_decode(stored, stored_bytes, destination, raw_bytes);
    }
    if (magic == kMxfp4RansMagic) {
        return mxfp4_rans_decode(stored, stored_bytes, destination, raw_bytes);
    }
    return false;
}

} // namespace ninfer
