#include "core/compressed_arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/mxfp4_rans.h"
#include "core/mxfp4_rans_gpu.h"
#include "core/pinned_memory.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <vector>

using namespace ninfer;
namespace {

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

struct Rng {
    std::uint64_t state;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return std::uint32_t(state >> 32);
    }
};

// MXFP4-like bytes: scales concentrated on the census contexts, E2M1 nibbles skewed small.
std::vector<std::uint8_t> synthetic(std::uint32_t segments, std::uint64_t seed, int mode) {
    const std::size_t bytes = std::size_t(segments) * kMxfp4SegmentBytes;
    std::vector<std::uint8_t> out(bytes);
    Rng rng{seed ? seed : 1};
    static constexpr std::uint8_t kNibble[32] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8,
                                                 9, 9, 10, 10, 11, 12, 13, 14, 15, 0, 1, 2, 8, 9, 3, 11};
    for (std::size_t at = 0; at < bytes; at += kMxfp4BlockBytes) {
        std::uint8_t scale = 120;
        if (mode == 0) { // skewed around the five contexts
            const std::uint32_t r = rng.next() % 100;
            scale = r < 8 ? 117 : r < 22 ? 119 : r < 62 ? 120 : r < 86 ? 121 : r < 96 ? 122 : 124;
        } else if (mode == 1) { // one context only (four empty alphabets)
            scale = 120;
        } else if (mode == 2) { // extreme exponents
            scale = (rng.next() & 1) ? 0 : 255;
        } else if (mode == 3) { // uniform scales, uniform nibbles: incompressible
            scale = std::uint8_t(rng.next());
        }
        out[at] = scale;
        for (int j = 1; j <= 16; ++j) {
            if (mode == 3) {
                out[at + j] = std::uint8_t(rng.next());
            } else if (mode == 4) { // all +0.0 (nibble 0)
                out[at + j] = 0;
            } else if (mode == 5) { // all -0.0 (nibble 8)
                out[at + j] = 0x88;
            } else {
                out[at + j] = std::uint8_t(kNibble[rng.next() & 31] |
                                           (kNibble[rng.next() & 31] << 4));
            }
        }
    }
    return out;
}

bool round_trip(const std::vector<std::uint8_t>& raw, const char* what,
                std::uint32_t* stored_out = nullptr) {
    std::vector<std::uint8_t> wire(raw.size()), back(raw.size());
    const std::uint32_t stored =
        mxfp4_rans_encode(raw.data(), std::uint32_t(raw.size()), wire.data());
    if (stored_out) { *stored_out = stored; }
    if (!mxfp4_rans_decode(wire.data(), stored, back.data(), std::uint32_t(raw.size()))) {
        std::printf("FAIL: %s (decode refused)\n", what);
        ++failures;
        return false;
    }
    if (back != raw) {
        std::printf("FAIL: %s (memcmp)\n", what);
        ++failures;
        return false;
    }
    // Segment-at-a-time parity against the whole decode.
    if (stored != raw.size()) {
        const auto header = mxfp4_rans_header(wire.data(), stored);
        expect(header.has_value(), "header parses");
        Mxfp4RansTables tables;
        expect(tables.build(*header), "tables build");
        std::vector<std::uint8_t> segment(kMxfp4SegmentBytes);
        const std::uint32_t nseg = std::uint32_t(raw.size() / kMxfp4SegmentBytes);
        for (std::uint32_t g = 0; g < nseg; ++g) {
            if (!tables.decode_segment(wire.data(), *header, g, segment.data()) ||
                std::memcmp(segment.data(), raw.data() + std::size_t(g) * kMxfp4SegmentBytes,
                            kMxfp4SegmentBytes) != 0) {
                std::printf("FAIL: %s (segment %u)\n", what, g);
                ++failures;
                return false;
            }
        }
    }
    return true;
}

void cpu_tests() {
    std::uint32_t stored = 0;
    round_trip(synthetic(2, 11, 0), "skewed 2 segments", &stored);
    expect(stored < 2 * kMxfp4SegmentBytes, "skewed blob compresses");
    round_trip(synthetic(24, 12, 0), "skewed full blob", &stored);
    std::printf("full synthetic blob: %zu -> %u bytes (R=%.6f)\n",
                std::size_t(24) * kMxfp4SegmentBytes, stored,
                double(stored) / double(24 * kMxfp4SegmentBytes));
    round_trip(synthetic(2, 13, 1), "single context");
    round_trip(synthetic(2, 14, 2), "extreme exponents");
    round_trip(synthetic(2, 15, 4), "all +0.0");
    round_trip(synthetic(2, 16, 5), "all -0.0");
    // +0.0 and -0.0 stay distinct symbols through the round trip.
    {
        auto raw = synthetic(1, 17, 0);
        for (std::size_t at = 0; at < raw.size(); at += kMxfp4BlockBytes) {
            raw[at + 1] = 0x80; // low nibble +0.0, high nibble -0.0
        }
        round_trip(raw, "signed zeros mixed");
    }
    // Incompressible data takes the raw fallback, byte for byte.
    {
        const auto raw = synthetic(2, 18, 3);
        std::vector<std::uint8_t> wire(raw.size());
        const std::uint32_t size =
            mxfp4_rans_encode(raw.data(), std::uint32_t(raw.size()), wire.data());
        expect(size == raw.size() && wire == raw, "incompressible falls back raw");
        round_trip(raw, "incompressible round trip");
    }
    // Uncodable shapes pass through raw; corrupt streams are refused, never misdecoded.
    {
        std::vector<std::uint8_t> odd(1000, 7), wire(1000), back(1000);
        expect(mxfp4_rans_encode(odd.data(), 1000, wire.data()) == 1000 && wire == odd,
               "uncodable shape stored raw");
        auto raw = synthetic(2, 19, 0);
        back.assign(raw.size(), 0);
        std::vector<std::uint8_t> good(raw.size());
        const std::uint32_t size =
            mxfp4_rans_encode(raw.data(), std::uint32_t(raw.size()), good.data());
        auto bad = good;
        bad[size / 2] ^= 0xff;
        expect(!mxfp4_rans_decode(bad.data(), size, back.data(),
                                  std::uint32_t(raw.size())) ||
                   back != raw,
               "corrupt stream never silently matches");
        expect(!mxfp4_rans_decode(good.data(), size - 2, back.data(),
                                  std::uint32_t(raw.size())),
               "truncated stream refused");
        expect(!mxfp4_rans_decode(good.data(), size, back.data(),
                                  std::uint32_t(raw.size()) + 17),
               "wrong raw size refused");
    }
}

void arena_tests() {
    CompressedArena arena(1 << 20);
    Rng rng{99};
    std::map<std::uint64_t, std::uint64_t> live; // offset -> requested bytes
    std::uint64_t used = 0;
    for (int i = 0; i < 20000; ++i) {
        if (!live.empty() && (rng.next() & 1)) {
            auto it = live.begin();
            std::advance(it, rng.next() % live.size());
            arena.free(it->first, it->second);
            used -= CompressedArena::round(it->second);
            live.erase(it);
        } else {
            const std::uint64_t want = 256 + rng.next() % 65536;
            if (const auto at = arena.allocate(want)) {
                expect(*at % 256 == 0, "arena offset aligned");
                for (const auto& [off, size] : live) {
                    const std::uint64_t end = off + CompressedArena::round(size);
                    expect(*at + CompressedArena::round(want) <= off || *at >= end,
                           "arena runs disjoint");
                }
                live.emplace(*at, want);
                used += CompressedArena::round(want);
            }
        }
        expect(arena.used_bytes() == used, "arena used accounting");
    }
    // Fragment, then prove a freed run is reused and neighbours coalesce.
    arena.clear();
    const auto a = arena.allocate(100000), b = arena.allocate(100000), c = arena.allocate(100000);
    expect(a && b && c, "arena sequential allocations");
    arena.free(*b, 100000);
    const auto d = arena.allocate(50000);
    expect(d == b, "arena reuses the freed run (best fit)");
    arena.free(*a, 100000);
    arena.free(*d, 50000);
    expect(arena.free_runs() == 2 && arena.largest_free() >= 100000 + 50000,
           "arena coalesces neighbours");
    arena.free(*c, 100000);
    expect(arena.free_runs() == 1 && arena.used_bytes() == 0, "arena drains to one run");
    expect(!arena.allocate((1 << 20) + 256), "arena refuses oversize");
}

// Real artifact blobs, when the validation harness extracted them: NINFER_RANS_BLOB_DIR
// holds blob-<index>.bin raw blobs and optionally sizes.txt ("<index> <census bytes>").
std::vector<std::vector<std::uint8_t>> real_blobs() {
    std::vector<std::vector<std::uint8_t>> out;
    const char* dir = std::getenv("NINFER_RANS_BLOB_DIR");
    if (!dir) { return out; }
    std::map<int, std::uint32_t> census;
    if (std::ifstream sizes{std::filesystem::path(dir) / "sizes.txt"}) {
        int index;
        std::uint32_t bytes;
        while (sizes >> index >> bytes) { census[index] = bytes; }
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (!name.starts_with("blob-") || !name.ends_with(".bin")) { continue; }
        const int index = std::stoi(name.substr(5, name.size() - 9));
        std::ifstream in(entry.path(), std::ios::binary | std::ios::ate);
        std::vector<std::uint8_t> raw(std::size_t(in.tellg()));
        in.seekg(0);
        in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
        std::uint32_t stored = 0;
        if (round_trip(raw, entry.path().c_str(), &stored) && census.contains(index)) {
            expect(stored == census[index], "stored size matches the frozen census");
            std::printf("real blob %d: %zu -> %u bytes (census %u)\n", index, raw.size(),
                        stored, census[index]);
        }
        out.push_back(std::move(raw));
    }
    return out;
}

int gpu_tests(const std::vector<std::vector<std::uint8_t>>& real) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    CUDA_CHECK(cudaSetDevice(0));
    // A batch of full-size blobs: real ones when provided, synthetic skew otherwise.
    constexpr int kBlobs = 192;
    std::vector<std::vector<std::uint8_t>> raws;
    for (int i = 0; i < kBlobs; ++i) {
        raws.push_back(real.empty() ? synthetic(24, 1000 + i, 0) : real[i % real.size()]);
    }
    const std::uint32_t raw_bytes = std::uint32_t(raws.front().size());
    std::vector<std::uint8_t> staged;
    std::vector<std::uint32_t> offsets, storeds;
    std::vector<std::uint8_t> wire(raw_bytes);
    for (const auto& raw : raws) {
        const std::uint32_t stored = mxfp4_rans_encode(raw.data(), raw_bytes, wire.data());
        offsets.push_back(std::uint32_t(staged.size()));
        storeds.push_back(stored);
        staged.insert(staged.end(), wire.begin(), wire.begin() + stored);
        while (staged.size() % 256) { staged.push_back(0); }
    }
    DeviceBuffer dev_staged(staged.size()), dev_out(std::size_t(kBlobs) * (raw_bytes + 512)),
        dev_jobs(sizeof(Mxfp4RansJob) * kBlobs), dev_error(4);
    PinnedHostBuffer host_error(4);
    *static_cast<std::uint32_t*>(host_error.data()) = 0;
    CUDA_CHECK(cudaMemcpy(dev_staged.p, staged.data(), staged.size(), cudaMemcpyHostToDevice));
    std::vector<Mxfp4RansJob> jobs(kBlobs);
    for (int i = 0; i < kBlobs; ++i) {
        jobs[i] = {static_cast<const std::uint8_t*>(dev_staged.p) + offsets[i],
                   static_cast<std::uint8_t*>(dev_out.p) + std::size_t(i) * (raw_bytes + 512),
                   storeds[i], raw_bytes, 512, 0};
    }
    CUDA_CHECK(cudaMemcpy(dev_jobs.p, jobs.data(), jobs.size() * sizeof(Mxfp4RansJob),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev_error.p, host_error.data(), 4, cudaMemcpyHostToDevice));
    const std::uint32_t segments = raw_bytes / std::uint32_t(kMxfp4SegmentBytes);
    auto* error_word = static_cast<std::uint32_t*>(dev_error.p);
    mxfp4_rans_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), kBlobs, segments,
                          error_word, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::uint32_t error = 1;
    CUDA_CHECK(cudaMemcpy(&error, dev_error.p, 4, cudaMemcpyDeviceToHost));
    expect(error == 0, "gpu decode reports no malformed stream");
    std::vector<std::uint8_t> back(std::size_t(kBlobs) * (raw_bytes + 512));
    CUDA_CHECK(cudaMemcpy(back.data(), dev_out.p, back.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < kBlobs; ++i) {
        const std::uint8_t* got = back.data() + std::size_t(i) * (raw_bytes + 512);
        if (std::memcmp(got, raws[i].data(), raw_bytes) != 0) {
            std::printf("FAIL: gpu parity blob %d\n", i);
            ++failures;
            break;
        }
        for (int t = 0; t < 512; ++t) {
            if (got[raw_bytes + t] != 0) {
                std::printf("FAIL: gpu guard not zeroed (blob %d)\n", i);
                ++failures;
                break;
            }
        }
    }
    // Latency at narrow-call batch sizes: one launch's wall time by job count.
    for (const std::uint32_t batch : {1u, 2u, 4u, 8u, 32u}) {
        cudaEvent_t b0, b1;
        CUDA_CHECK(cudaEventCreate(&b0));
        CUDA_CHECK(cudaEventCreate(&b1));
        constexpr int kTries = 50;
        CUDA_CHECK(cudaEventRecord(b0));
        for (int r = 0; r < kTries; ++r) {
            mxfp4_rans_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), batch,
                                  segments, error_word, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(b1));
        CUDA_CHECK(cudaDeviceSynchronize());
        float bms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&bms, b0, b1));
        std::printf("gpu rANS latency: batch %u -> %.1f us/launch\n", batch,
                    double(bms) * 1000.0 / kTries);
        CUDA_CHECK(cudaEventDestroy(b0));
        CUDA_CHECK(cudaEventDestroy(b1));
    }
    // Throughput: raw output bytes a second over repeated batched decodes.
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    constexpr int kRounds = 20;
    CUDA_CHECK(cudaEventRecord(begin));
    for (int r = 0; r < kRounds; ++r) {
        mxfp4_rans_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), kBlobs, segments,
                              error_word, nullptr);
    }
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaDeviceSynchronize());
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    const double gbs = double(kRounds) * kBlobs * raw_bytes / (ms / 1000.0) / 1e9;
    std::printf("gpu rANS decode: %.2f GB/s raw output (%d blobs x %d rounds, %.1f ms)\n",
                gbs, kBlobs, kRounds, ms);
    expect(gbs >= 14.10, "gpu decode stays hidden behind PCIe Gen 3 (>= 14.10 GB/s)");
    return failures ? 1 : 0;
}

} // namespace

void nmr2_cpu_tests(const std::vector<std::vector<std::uint8_t>>& real) {
    const auto check_v2 = [&](const std::vector<std::uint8_t>& raw, const char* what,
                              std::uint32_t* out_stored = nullptr) {
        std::vector<std::uint8_t> wire(raw.size()), back(raw.size());
        const std::uint32_t stored =
            mxfp4_rans_v2_encode(raw.data(), std::uint32_t(raw.size()), wire.data());
        if (out_stored) { *out_stored = stored; }
        expect(mxfp4_rans_v2_decode(wire.data(), stored, back.data(), std::uint32_t(raw.size())),
               what);
        expect(back == raw, what);
        std::vector<std::uint8_t> back_any(raw.size());
        expect(mxfp4_rans_any_decode(wire.data(), stored, back_any.data(), std::uint32_t(raw.size())),
               "any_decode v2");
        expect(back_any == raw, "any_decode v2 memcmp");
        if (stored != raw.size()) {
            const auto hdr = mxfp4_rans_v2_header(wire.data(), stored);
            expect(hdr.has_value(), "nmr2 header parses");
            expect(sizeof(Mxfp4RansV2Header) == 1460, "nmr2 header == 1460 B");
            Mxfp4RansTables tables;
            expect(tables.build(*hdr), "nmr2 tables build");
            const std::uint32_t nseg = std::uint32_t(raw.size() / kMxfp4SegmentBytesV2);
            std::vector<std::uint8_t> seg(kMxfp4SegmentBytesV2);
            for (std::uint32_t g = 0; g < nseg; ++g) {
                if (!tables.decode_segment(wire.data(), *hdr, g, seg.data()) ||
                    std::memcmp(seg.data(), raw.data() + std::size_t(g) * kMxfp4SegmentBytesV2,
                                kMxfp4SegmentBytesV2) != 0) {
                    std::printf("FAIL: nmr2 %s segment %u\n", what, g);
                    ++failures;
                    break;
                }
            }
            // Corrupt stream refusal
            auto bad = wire;
            bad[stored - 1] ^= 0xFFu;
            expect(!mxfp4_rans_v2_decode(bad.data(), stored, back.data(),
                                         std::uint32_t(raw.size())),
                   "nmr2 corrupt tail refused");
            expect(!mxfp4_rans_v2_decode(wire.data(), stored - 2, back.data(),
                                         std::uint32_t(raw.size())),
                   "nmr2 truncated refused");
        }
    };
    std::uint32_t stored = 0;
    const auto full_syn = synthetic(24, 212, 0);
    check_v2(full_syn, "nmr2 full skewed", &stored);
    std::printf("NMR2 full synthetic blob: %zu -> %u bytes (R=%.6f)\n",
                full_syn.size(), stored, double(stored) / double(full_syn.size()));
    check_v2(synthetic(24, 213, 1), "nmr2 single context");
    check_v2(synthetic(24, 214, 2), "nmr2 extreme exponents");
    check_v2(synthetic(24, 215, 4), "nmr2 all +0.0");
    check_v2(synthetic(24, 216, 5), "nmr2 all -0.0");
    {
        const auto incomp = synthetic(24, 218, 3);
        std::uint32_t s = 0;
        check_v2(incomp, "nmr2 incompressible raw fallback", &s);
        expect(s == incomp.size(), "nmr2 raw fallback keeps raw size");
    }
    std::uint64_t raw_sum = 0, st_sum = 0;
    for (std::size_t i = 0; i < real.size(); ++i) {
        std::uint32_t s = 0;
        check_v2(real[i], "nmr2 real blob", &s);
        raw_sum += real[i].size();
        st_sum += s;
    }
    if (raw_sum) {
        std::printf("NMR2 real aggregate (%zu blobs): R=%.6f\n",
                    real.size(), double(st_sum) / double(raw_sum));
    }
}

int nmr2_gpu_tests(const std::vector<std::vector<std::uint8_t>>& real) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) { return 77; }
    CUDA_CHECK(cudaSetDevice(0));
    int clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
    const double clock_mhz = double(clock_khz) / 1000.0;

    constexpr int kBlobs = 192;
    std::vector<std::vector<std::uint8_t>> raws;
    for (int i = 0; i < kBlobs; ++i) {
        raws.push_back(real.empty() ? synthetic(24, 3000 + i, 0) : real[i % real.size()]);
    }
    const std::uint32_t raw_bytes = std::uint32_t(raws.front().size());
    std::vector<std::uint8_t> staged;
    std::vector<std::uint32_t> offsets, storeds;
    std::vector<std::uint8_t> wire(raw_bytes);
    for (const auto& raw : raws) {
        const std::uint32_t stored = mxfp4_rans_v2_encode(raw.data(), raw_bytes, wire.data());
        offsets.push_back(std::uint32_t(staged.size()));
        storeds.push_back(stored);
        staged.insert(staged.end(), wire.begin(), wire.begin() + stored);
        while (staged.size() % 256) { staged.push_back(0); }
    }
    DeviceBuffer dev_staged(staged.size()), dev_out(std::size_t(kBlobs) * (raw_bytes + 512)),
        dev_jobs(sizeof(Mxfp4RansJob) * kBlobs), dev_error(4);
    CUDA_CHECK(cudaMemcpy(dev_staged.p, staged.data(), staged.size(), cudaMemcpyHostToDevice));
    std::vector<Mxfp4RansJob> jobs(kBlobs);
    for (int i = 0; i < kBlobs; ++i) {
        jobs[i] = {static_cast<std::uint8_t*>(dev_staged.p) + offsets[i],
                   static_cast<std::uint8_t*>(dev_out.p) + std::size_t(i) * (raw_bytes + 512),
                   storeds[i], raw_bytes, 512, 0};
    }
    CUDA_CHECK(cudaMemcpy(dev_jobs.p, jobs.data(), jobs.size() * sizeof(Mxfp4RansJob),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dev_error.p, 0, 4));
    const std::uint32_t segments = raw_bytes / std::uint32_t(kMxfp4SegmentBytesV2);
    auto* error_word = static_cast<std::uint32_t*>(dev_error.p);
    mxfp4_rans_v2_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), kBlobs, segments,
                             error_word, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::uint32_t error = 1;
    CUDA_CHECK(cudaMemcpy(&error, dev_error.p, 4, cudaMemcpyDeviceToHost));
    expect(error == 0, "gpu nmr2 decode reports no malformed stream");
    std::vector<std::uint8_t> got(raw_bytes + 512);
    for (int i = 0; i < kBlobs; ++i) {
        CUDA_CHECK(cudaMemcpy(got.data(),
                              static_cast<std::uint8_t*>(dev_out.p) +
                                  std::size_t(i) * (raw_bytes + 512),
                              got.size(), cudaMemcpyDeviceToHost));
        if (std::memcmp(got.data(), raws[i].data(), raw_bytes) != 0) {
            std::printf("FAIL: gpu nmr2 blob %d memcmp mismatch\n", i);
            ++failures;
            break;
        }
        bool tail_ok = true;
        for (std::uint32_t z = raw_bytes; z < raw_bytes + 512; ++z) { tail_ok &= got[z] == 0; }
        expect(tail_ok, "gpu nmr2 zero tail intact");
    }
    // Warmup GPU boost clocks + latency sweep.
    for (int w = 0; w < 10; ++w) {
        mxfp4_rans_v2_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), kBlobs, segments,
                                 error_word, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const std::uint32_t batch : {1u, 2u, 4u, 8u, 16u, 32u, 48u}) {
        cudaEvent_t b0, b1;
        CUDA_CHECK(cudaEventCreate(&b0));
        CUDA_CHECK(cudaEventCreate(&b1));
        constexpr int kTries = 100;
        CUDA_CHECK(cudaEventRecord(b0));
        for (int r = 0; r < kTries; ++r) {
            mxfp4_rans_v2_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), batch,
                                     segments, error_word, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(b1));
        CUDA_CHECK(cudaDeviceSynchronize());
        float bms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&bms, b0, b1));
        const double us = double(bms) * 1000.0 / kTries;
        const double cy_per_step = batch == 1 ? (us * clock_mhz / 528.0) : 0.0;
        if (batch == 1) {
            std::printf("gpu NMR2 latency: batch 1 -> %.2f us/launch (%.1f cy/step @ %.0f MHz)\n",
                        us, cy_per_step, clock_mhz);
        } else {
            std::printf("gpu NMR2 latency: batch %u -> %.2f us/launch\n", batch, us);
        }
        CUDA_CHECK(cudaEventDestroy(b0));
        CUDA_CHECK(cudaEventDestroy(b1));
    }
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    constexpr int kRounds = 40;
    CUDA_CHECK(cudaEventRecord(begin));
    for (int r = 0; r < kRounds; ++r) {
        mxfp4_rans_v2_decode_gpu(static_cast<const Mxfp4RansJob*>(dev_jobs.p), kBlobs, segments,
                                 error_word, nullptr);
    }
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaDeviceSynchronize());
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    const double gbs = double(kRounds) * kBlobs * raw_bytes / (ms / 1000.0) / 1e9;
    std::printf("gpu NMR2 decode: %.2f GB/s raw output (%d blobs x %d rounds, %.1f ms)\n",
                gbs, kBlobs, kRounds, ms);
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return failures ? 1 : 0;
}

int main() {
    cpu_tests();
    arena_tests();
    const auto real = real_blobs();
    nmr2_cpu_tests(real);
    if (failures) { return 1; }
    const int gpu = gpu_tests(real);
    if (gpu != 0) { return gpu; }
    const int gpu2 = nmr2_gpu_tests(real);
    if (gpu2 != 0) { return gpu2; }
    std::printf("mxfp4 rans: PASS\n");
    return 0;
}
