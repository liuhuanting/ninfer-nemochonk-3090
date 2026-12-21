// g++ -std=c++20 -O3 -pthread. stdin: 56 verified artifact offsets, ordered
// by target layer, then w1/w2. stdout: wire bytes and raw flag per blob.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/resource.h>

using U = std::uint32_t;
using H = std::uint16_t;
using B = std::uint8_t;
constexpr U blocks = 98304, raw = blocks * 17, segment = 4096;
constexpr U nseg = blocks / segment, lanes = 32, lower = 65536;
constexpr U count = 56 * 512;
static_assert(std::endian::native == std::endian::little);
struct Header {
    U magic, size, groups, restart;
    H scales[256], code[5][16];
    U offsets[nseg + 1];
};
static_assert(sizeof(Header) == 788);
struct Entry {
    std::uint64_t offset;
    U bytes, fallback;
};
static_assert(sizeof(Entry) == 16);
static void require(bool ok) { if (!ok) std::abort(); }
static int context(int e) { return std::clamp(e - 118, 0, 4); }
static U symbol(const B* block, U lane) {
    return (block[1 + lane % 16] >> (lane >= 16 ? 4 : 0)) & 15;
}
template<int N> void normalize(const U (&hist)[N], H (&cdf)[N]) {
    U total = 0, used = 0;
    for (U h : hist) { total += h; used += h != 0; }
    U sum = 0, seen = 0;
    for (int i = 0; i < N; ++i) {
        sum += hist[i];
        seen += hist[i] != 0;
        cdf[i] = total ? H(seen + std::uint64_t(sum) * (4096 - used) / total) : 4096;
    }
}
struct Encoder {
    U x[lanes];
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
U encode(const B* src, B* dst) {
    U scales[256]{}, codes[5][16]{};
    for (U i = 0; i < blocks; ++i) {
        const B* p = src + i * 17;
        ++scales[*p];
        auto& h = codes[context(*p)];
        for (U j = 1; j <= 16; ++j) { ++h[p[j] & 15]; ++h[p[j] >> 4]; }
    }
    Header h{0x31524d4e, 0, blocks, segment};
    normalize(scales, h.scales);
    for (int i = 0; i < 5; ++i) normalize(codes[i], h.code[i]);
    U pos = sizeof h;
    H stack[segment * 33];
    for (U g = 0; g < nseg; ++g) {
        h.offsets[g] = pos;
        Encoder e{};
        std::fill_n(e.x, lanes, lower);
        e.ptr = std::end(stack);
        const B* base = src + g * segment * 17;
        for (U i = segment; i--;) {
            const B* p = base + i * 17;
            const auto* cdf = h.code[context(*p)];
            for (U j = lanes; j--;) e.put(j, symbol(p, j), cdf);
        }
        for (U i = segment; i--;) e.put(i % lanes, base[i * 17], h.scales);
        const U size = U(std::end(stack) - e.ptr) * 2;
        if (pos + sizeof e.x + size >= raw) {
            std::memcpy(dst, src, raw);
            return raw;
        }
        std::memcpy(dst + pos, e.x, sizeof e.x);
        pos += sizeof e.x;
        std::memcpy(dst + pos, e.ptr, size);
        pos += size;
    }
    h.size = h.offsets[nseg] = pos;
    std::memcpy(dst, &h, sizeof h);
    return pos;
}
struct Decoder {
    U x[lanes];
    const H* ptr;
    // Temporary inverse indices derived solely from the compact wire CDFs.
    struct Table {
        B index[4096];
        H start[256], freq[256];
        void build(const H* cdf, int n) {
            U prev = 0;
            for (int i = 0; i < n; ++i) {
                require(cdf[i] >= prev && cdf[i] <= 4096);
                std::memset(index + prev, i, cdf[i] - prev);
                start[i] = H(prev);
                freq[i] = H(cdf[i] - prev);
                prev = cdf[i];
            }
            require(prev == 4096);
        }
    };
    U get(U lane, const Table& t) {
        U a = x[lane], slot = a & 4095, s = t.index[slot];
        a = (a >> 12) * t.freq[s] + slot - t.start[s];
        if (a < lower) a = (a << 16) | *ptr++;
        x[lane] = a;
        return s;
    }
};
void decode(const B* src, U bytes, B* out) {
    if (bytes == raw) { std::memcpy(out, src, raw); return; }
    Header h;
    std::memcpy(&h, src, sizeof h);
    require(h.magic == 0x31524d4e && h.size == bytes && h.offsets[nseg] == bytes);
    Decoder::Table scales, values[5];
    scales.build(h.scales, 256);
    for (int i = 0; i < 5; ++i) values[i].build(h.code[i], 16);
    for (U g = 0; g < nseg; ++g) {
        Decoder d{};
        std::memcpy(d.x, src + h.offsets[g], sizeof d.x);
        d.ptr = reinterpret_cast<const H*>(src + h.offsets[g] + sizeof d.x);
        B* base = out + g * segment * 17;
        for (U i = 0; i < segment; ++i) base[17 * i] = B(d.get(i % lanes, scales));
        for (U i = 0; i < segment; ++i) {
            B* p = base + 17 * i;
            const auto& table = values[context(*p)];
            for (U j = 0; j < 16; ++j) p[1 + j] = B(d.get(j, table));
            for (U j = 0; j < 16; ++j) p[1 + j] |= B(d.get(j + 16, table) << 4);
        }
        require(reinterpret_cast<const B*>(d.ptr) == src + h.offsets[g + 1]);
        for (auto a : d.x) require(a == lower);
    }
}
int main(int argc, char** argv) {
    require(argc == 2);
    const int fd = open(argv[1], O_RDONLY | O_DIRECT | O_CLOEXEC);
    require(fd >= 0);
    std::array<long, 56> offsets{};
    for (auto& off : offsets) require(std::scanf("%ld", &off) == 1 && off % 512 == 0);
    std::vector<Entry> records(count);
    std::atomic<U> next{};
    auto work = [&] {
        auto* src = static_cast<B*>(std::aligned_alloc(4096, raw));
        std::vector<B> wire(raw), check(raw);
        for (;;) {
            U i = next.fetch_add(1);
            if (i >= count) break;
            const auto offset = offsets[i / 512] + (i % 512) * raw;
            require(pread(fd, src, raw, offset) == raw);
            const U bytes = encode(src, wire.data());
            decode(wire.data(), bytes, check.data());
            require(!std::memcmp(src, check.data(), raw));
            records[i] = {0, bytes, bytes == raw};
        }
        std::free(src);
    };
    std::thread workers[6];
    for (auto& t : workers) t = std::thread(work);
    for (auto& t : workers) t.join();
    close(fd);
    for (auto r : records) std::printf("%u %u\n", r.bytes, r.fallback);
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    std::fprintf(stderr, "%u verified; peak RSS %ld KiB\n", count, usage.ru_maxrss);
}
